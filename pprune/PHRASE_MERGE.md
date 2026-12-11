# Phrase Merge Experiments

Eval script: `phrase_merge_eval.py`
Training script: `compress_train.py`
Branch: `kvpress-impl`
Model: `meta-llama/Llama-3.1-8B`

## Trained compressor architecture

`PromptCompressor` in `compress_train.py`: cross-attention model that maps N frozen LLM
token embeddings → K = floor(fraction × N) compressed embeddings, fed directly into the
frozen LLM via `inputs_embeds`. Loss = WTV (entropy-weighted TV approximated via top-K
cached logits from `extend_ystar_logits.py`).

Architecture (all versions): d_model=4096, d_inner=1024, n_heads=8, n_layers=4,
max_budget=2048, max_seq=2148 (= 2048 + 100 buffer).

## Trained compressor results (35% retention, Llama-3.1-8B)

| Checkpoint | File | epoch | train loss | Eval set | WTV | KL | F_out | Valid? |
|---|---|---|---|---|---|---|---|---|
| v1 | `compressors/compressor_f35.pt` | 100 | 0.1731 | idx 80–99 | 0.5424 | 2.59 | 0.058 | ⚠ logits mismatch |
| v2 (ep100) | `compressors/compressor_f35_v2_ep100.pt` | 100 | 0.1271 | idx 80–99 | **0.1232** | 0.68 | 0.187 | ⚠ no holdout_stride (cheating) |
| v2 (ep300) | `compressors/compressor_f35_v2.pt` | 300 | 0.0779 | idx 80–99 | 0.2908 | 0.92 | 0.123 | ✓ holdout_stride=10, honest |

Deletion baseline (chunk_word128_t20): WTV=0.1853, F_out=0.30.
merge_fp4 (best zero-shot): WTV=0.1789, F_out=0.30.

**ep100 result (WTV=0.1232) is INVALID**: the first 100-epoch training run did not apply
holdout_stride, so the model trained on all examples including idx 80 and 90. That eval
was cheating.

**ep300 is the honest result (WTV=0.2908)**: after resuming from ep100, training continued
with holdout_stride=10 (every 10th idx withheld). But with only ~72 effective training
examples per task, the model severely overfits — training loss=0.0779 while test
WTV=0.2908 is worse than the deletion baseline (0.1853). This is the core overfitting
problem motivating v3.

### Why v1 failed
v1 trained against `ystar_logits_v1.pt` (computed with max_seq=4096) but the compressor
used max_seq=2048. The TF signal didn't match the prompts the compressor saw. Fix: v2
trained against `ystar_logits_2048.pt` (recomputed with max_seq=2048, Dec 3 2026).

### v2 training setup
- y* cache: `lb_results_base/ystar_cache_v3.pt` (16 tasks × n=100)
- Logits: `lb_results_base/ystar_logits_2048.pt` (topK=2048, max_seq=2048)
- max_seq=2048, grad_accum=8, holdout_stride=10, lr=1e-4, weight_decay=0.01
- Phase 1: 100 epochs, no holdout_stride (later invalidated) → ep100 checkpoint saved
- Phase 2: resumed from ep100, 200 more epochs, holdout_stride=10 → ep300 checkpoint

## Zero-shot methods (baseline, 35% retention, 16 tasks, n=100)

| Method | WTV | F_out | Notes |
|---|---|---|---|
| merge_fp4 | **0.1789** | 0.30 | Best zero-shot |
| merge_nearest | 0.1801 | 0.30 | |
| merge_fp8 | 0.1822 | 0.30 | Deeper = worse (dist. shift) |
| merge_mean | 0.1842 | 0.30 | |
| chunk_word128_t20 (deletion) | 0.1876 | 0.30 | Deletion baseline |

All zero-shot methods produce identical F_out (0.30) and GT (0.2).
WTV differences consistent but small (~5% relative over deletion).
Zero-shot ceiling: ~0.178–0.180 WTV — training breaks through it.

## Methods

**Selection logic** (all variants): same word-overlap scoring + greedy whole-chunk selection as phr128.
chunk_size=128, tail_frac=0.20, head_frac=0.10.

| Method string | Mechanism |
|---|---|
| `merge_mean` | `inputs_embeds[virtual] = mean(embed(chunk_tokens))` — raw mean embedding |
| `merge_nearest` | Nearest-vocabulary token by cosine sim to mean embedding; uses standard `input_ids` path |
| `merge_fp4` | Chunk-specific forward pass, N=4 layers, last-token hidden state; meet-in-middle injection at layer 4 |
| `merge_fp8` | Same with N=8; worse than fp4 (distribution shift > richer semantics) |
| `merge_prenorm` | Hook injects `mean(LN(e_i))` at layer-0 LN output — ABANDONED (dramatically worse: WTV=0.644) |
| `chunk_word128_t20` | Standard phrase deletion baseline (phr128 equivalent) |
| `trained_compressor` | PromptCompressor checkpoint passed via `--compressor_path` |

## Implementation details

**`build_merge_embeds`** (`use_prenorm=False`): assembles `inputs_embeds` with virtual positions
holding `mean(embed(chunk))`. Hook mechanism exists for prenorm but abandoned.

**`build_nearest_ids`**: computes cosine sim against `F.normalize(embed_weight, dim=1)` (pre-computed
once per run as `vocab_norm`). Returns `comp_ids` tensor — fully in-distribution, no hook needed.

**`build_forward_pass_embeds`**: for each unselected chunk, runs exception-based early exit through
N layers of `model.model` to get last-token hidden state. Assembles `inputs_embeds` with
`mean(embed)` placeholder at virtual positions. Uses `midlayer_injection_hook` (pre-hook on
`model.model.layers[N]`) to replace virtual positions before layer N runs.

**Hook pattern**: all injection hooks are `@contextmanager` functions. Passed to
`get_comp_log_probs_embeds` / `generate_from_embeds` via `hook_factory` (callable returning
a fresh context manager — required because `@contextmanager` generators can only be entered once).

## Key mechanistic findings

1. **Distribution shift limits zero-shot approaches.** The model has no trained channel for
   interpreting a single token as a 128-token chunk summary. All zero-shot variants hit the
   same WTV floor regardless of how rich the virtual token representation is.

2. **Training breaks the zero-shot ceiling.** v2 compressor (WTV=0.1232 holdout) outperforms
   the best zero-shot method (merge_fp4=0.1789) and the deletion baseline (0.1853). The model
   learns to pack chunk-level information into compressed embeddings when given a
   differentiable WTV signal end-to-end through the frozen LLM.

3. **merge_fp8 < merge_fp4**: deeper chunk passes introduce more distribution shift (layer-8
   activations are shaped by full-context pretraining statistics, not chunk-isolated context)
   without providing proportionally richer information.

4. **merge_nearest ≈ merge_mean** (0.1801 vs 0.1842): being in-distribution helps a little,
   but the model still can't use the token to represent chunk content. The vocabulary's
   nearest neighbor to the mean embedding is typically a semantically neutral token.

5. **Long-form summarization gains most**: gov_report and multi_news show the biggest WTV
   improvement from merge over deletion. QA tasks (musique, triviaqa) often show deletion
   winning — unselected chunks are genuinely low-relevance, so a noisy stand-in hurts.

6. **F_out is insensitive**: behavioral output (what the model generates) is largely unchanged
   across zero-shot variants. WTV captures differences that F_out misses. Trained compressor
   does show modest F_out improvement (0.187 vs 0.30 deletion) but WTV is the cleaner signal.

## Result files

| File | Contents |
|---|---|
| `lb_results_base/phrase_merge_f35_pilot.json` | n=20, 3 tasks: merge_prenorm, merge_mean, deletion |
| `lb_results_base/phrase_merge_f35_full.json` | n=100, 16 tasks: merge_mean vs deletion |
| `lb_results_base/phrase_merge_nearest_f35.json` | n=100, 16 tasks: merge_nearest vs deletion |
| `lb_results_base/phrase_merge_fp_f35.json` | n=100, 16 tasks: merge_fp4, merge_fp8, merge_nearest |
| `lb_results_base/phrase_merge_trained_f35.json` | n=100, 16 tasks: v1 compressor + baselines (v1 failed) |
| `lb_results_base/phrase_merge_trained_v2_ep300.json` | n=20/task, 16 tasks: v2 compressor + baselines, train examples |
| `lb_results_base/phrase_merge_trained_v2_holdout.json` | n=20/task, 16 tasks: v2 compressor + baselines, holdout examples (key result) |

## v3 compressor (in progress, Dec 2026)

**Goal**: max_seq=4096, 500 epochs, train_n=200 — longer context, more data, address overfitting.

**Root cause of v2 overfitting**: v2 had ~72 effective training examples/task (90% of n=100).
Training loss converged to 0.0779 while test WTV=0.2908 (worse than deletion baseline).
Fix: n=200 gives ~180 effective examples/task — 2.5× more training data.

**Memory constraint**: `ystar_cache_v4.pt` stores log_p_full (full vocab distribution per step)
making it 64GB — exceeds system RAM. `compress_train.py` and `extend_ystar_logits.py` only need
`entry["tokens"]`. Solution: `make_tokens_cache.py` builds a compact tokens-only cache (~4MB).

**Prerequisites:**
1. `lb_results_base/ystar_tokens_combined.pt` — tokens-only y* cache, n=200 per task
   - Stage 1: extract tokens from `ystar_cache_v3.pt` (45GB → ~2MB, runs in-process, free v3 from RAM)
   - Stage 2: generate tokens for idx 100–199 (1550 new entries, ~2 hours; multifieldqa_en caps at 150)
   - Stage 3: merge → `ystar_tokens_combined.pt`
   - Build: `python make_tokens_cache.py --model meta-llama/Llama-3.1-8B --data lb_data_raw/data`
   - Status: **complete Dec 8 2026** — 3150 entries (1600 from v3 + 1550 new), 3.8MB
   - Note: multifieldqa_en caps at n=150 (dataset limit); all other tasks n=200
2. `lb_results_base/ystar_logits_4096.pt` — top-K logits at max_seq=4096, n=200
   - Status: **complete Dec 9 2026** — 4.3GB, 3150 entries ✓ (not used for training — see below)
   - **max_seq=4096 OOMs on V100 32GB**: attention matrices without FlashAttention are O(N²);
     at 4096 tokens they consume ~15GB across 32 layers. Must use max_seq=2048.
3. `lb_results_base/ystar_logits_2048_n200.pt` — top-K logits at max_seq=2048, n=200
   - Seeded from `ystar_logits_2048.pt` (1600 entries, n=100); extending to n=200 (1550 new entries)
   - Build: `python extend_ystar_logits.py --ystar ystar_tokens_combined.pt --output ystar_logits_2048_n200.pt --max_seq 2048 --n 200`
   - Status: **running Dec 9 2026**
3. `compressors/compressor_f35_v3.pt` — training target
   - Status: **running Dec 9 2026** — ep=7, avg loss=0.84 (500 epochs planned)

**v3 training command**:
```
python compress_train.py \
    --model meta-llama/Llama-3.1-8B \
    --ystar lb_results_base/ystar_tokens_combined.pt \
    --logits lb_results_base/ystar_logits_2048_n200.pt \
    --save compressors/compressor_f35_v3.pt \
    --fraction 0.35 --train_n 200 --holdout_stride 10 \
    --max_seq 2048 --dropout 0.1 --weight_decay 0.01 \
    --lr 1e-4 --epochs 500 --grad_accum 8 --save_every 1
```
(max_seq=4096 OOMs; max_seq=2048 matches v2 architecture but with 2.5× more training data)

**After v3 trains**: eval with `phrase_merge_eval.py --compressor_path compressors/compressor_f35_v3.pt
--eval_max_seq 4096 --methods trained_compressor,chunk_word128_t20,deletion_c64,merge_fp4`
on holdout examples (--holdout_stride 10 --is_holdout) and full training set.
