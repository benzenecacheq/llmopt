# Phrase Merge Experiments

Eval script: `phrase_merge_eval.py`
Branch: `kvpress-impl`
Model: `meta-llama/Llama-3.1-8B`
y* cache: `lb_results_base/ystar_cache_v3.pt` (16 tasks × 100 examples)

## Summary of findings (all at 35% retention, 16 tasks, n=100)

| Method | WTV | F_out | Notes |
|---|---|---|---|
| merge_fp4 | **0.1789** | 0.30 | Best overall |
| merge_nearest | 0.1801 | 0.30 | |
| merge_fp8 | 0.1822 | 0.30 | Deeper = worse (dist. shift) |
| merge_mean | 0.1842 | 0.30 | |
| chunk_word128_t20 (deletion) | 0.1876 | 0.30 | Baseline |

All five methods produce identical F_out (0.30) and GT (0.2).
WTV differences are consistent but small (~5% relative over deletion).
The zero-shot ceiling appears to be ~0.178–0.180 WTV.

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

2. **merge_fp8 < merge_fp4**: deeper chunk passes introduce more distribution shift (layer-8
   activations are shaped by full-context pretraining statistics, not chunk-isolated context)
   without providing proportionally richer information.

3. **merge_nearest ≈ merge_mean** (0.1801 vs 0.1842): being in-distribution helps a little,
   but the model still can't use the token to represent chunk content. The vocabulary's
   nearest neighbor to the mean embedding is typically a semantically neutral token.

4. **Long-form summarization gains most**: gov_report and multi_news show the biggest WTV
   improvement from merge over deletion. QA tasks (musique, triviaqa) often show deletion
   winning — unselected chunks are genuinely low-relevance, so a noisy stand-in hurts.

5. **F_out is insensitive**: behavioral output (what the model generates) is unchanged across
   all five methods. WTV (distributional faithfulness) captures the difference; F_out does not.

## Result files

| File | Contents |
|---|---|
| `lb_results_base/phrase_merge_f35_pilot.json` | n=20, 3 tasks: merge_prenorm, merge_mean, deletion |
| `lb_results_base/phrase_merge_f35_full.json` | n=100, 16 tasks: merge_mean vs deletion |
| `lb_results_base/phrase_merge_nearest_f35.json` | n=100, 16 tasks: merge_nearest vs deletion |
| `lb_results_base/phrase_merge_fp_f35.json` | n=100, 16 tasks: merge_fp4, merge_fp8, merge_nearest |

## Next directions

1. **Training**: fine-tune the model to consume virtual/summary tokens (AutoCompressor-style).
   Having the selection mechanism already in place is an advantage over AutoCompressor.

2. **Chunk-level forward pass with more config space** (see `PHRASE_MERGE.md` §implementation):
   - Try injection at a later layer (N=16) with the meet-in-middle scheme
   - Try mean-of-all-tokens at layer N instead of last-token
   - Try absolute document positions for the chunk pass instead of relative 0..k-1

3. **Smaller chunks**: chunk_size=32 or 64 gives more virtual tokens per chunk, increasing
   capacity to represent the compressed content. Tradeoff: more positions consumed.

4. **Mixture**: keep top-scoring chunks verbatim (as now), use nearest-vocab for medium-scoring
   chunks, and drop lowest-scoring chunks entirely. Avoids adding noise where content is irrelevant.
