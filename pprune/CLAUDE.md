# pprune — KV Cache Compression Papers

## Project overview

**`paper_wtv.tex`** — **Active submission** (Nov 2026). Title: "Faithfulness over Accuracy:
Rethinking KV Cache Compression". Replaces `paper_kv_faithfulness.tex` as primary paper.
Uses WTV (Weighted Total Variation) and F_out as faithfulness metrics instead of KL.
Compile with XeLaTeX (requires fontspec + unicode-math).

**Section structure (Nov 2026):**
- §1 Introduction
- §2 Background and Related Work
- §3 Ground-Truth Evaluation: §3.1 Setup, §3.2 Ground-Truth Results
- §4 Faithfulness Metrics: §4.1 Why GT Falls Short, §4.2 Output Faithfulness (F_out),
  §4.3 WTV Faithfulness (F_WTV), §4.4 Why These Two Metrics?
- §5 Faithfulness Results: §5.1 Output Faithfulness Results, §5.2 WTV Faithfulness: Main Results
- §6 Eviction Geometry and Faithfulness: §6.1 The Mechanism, §6.2 Empirical Evidence,
  §6.3 Synthetic Gap-Structure Analysis
- §7 Why Compression Quality Appears Better Than It Actually Is: §7.1 Enrichment and the
  Short-Answer Advantage, §7.2 Output-Length Effects, §7.3 The Selection Blind Spot
- §8 Inference Performance: §8.1 Base Model Timing, §8.2 Instruct Model Timing at Extreme
  Budgets, §8.3 Deployment Implications
- §9 Conclusion
- Appendix A: GT Accuracy per task; B: WTV per task; C: F_out per task; D: KL per task

**Key design choices:** F_out appears before WTV in §4 and §5 (more interpretable, more
prominent in later sections). GT results in §3 precede the metric critique in §4 (reader
sees evidence before the critique lands). Section cross-references are literal §X.Y in body
text; \ref{} on sections returns empty — always use hardcoded numbers.

**§7.2 edits (Dec 2026):**
- WTV mechanism paragraph rewritten: replaced incorrect "attention dominated by prior outputs"
  explanation with enrichment-loss explanation (enriched cache approximates full model early;
  divergence widens as generation requires specific recall not in top-attended set; Naive
  flatness is the empirical control isolating enrichment as the driver).
- Final-bin drop (≈441 words, ≈600 tokens): drops task-composition claim; explained solely by
  teacher-forced dilution — all five methods drop 15–24% in that bin including Naive, so the
  common mechanism is shared y* context growing as a fraction of the conditioning signal.
- New rebuttal paragraph after WTV figure: argues WTV contradicts the "inevitable divergence"
  deflation of F_out convergence. At 375 words SnapKV's WTV is still 1.5× better than Naive
  (0.112 vs 0.166); the qualitative gap persists throughout; F_out just can't see it.

**`paper_quant.tex`** — **New paper** (Dec 2026). Title: "Weight Quantization vs. KV Cache
Eviction: A Faithfulness Comparison". Compares LLM.int8, NF4, FP4 (bitsandbytes) against
SnapKV at 65%/50%/35% using GT, F_out, and WTV metrics. Compile with XeLaTeX.
- §1 Introduction, §2 Background, §3 Setup, §4 Results (Tab 1: GT/F_out/WTV), §5 Inference
  Performance (Tab: timing), §6 Discussion, §7 Conclusion
- Quantization results from `wtv_quant_eval.py` on bender (int8_v4, int4_v3/nf4_v3, fp4_v3)
- Timing from `lb_results_base/timing_quant.json` (IO V100-32GB, all 4 modes same hardware)
- **int8**: GT=25.0%, F_out=69.6%, WTV=0.053 — comparable to SnapKV+rot 65%
- **NF4**: GT=23.3%, F_out=53.3%, WTV=0.122
- **FP4**: GT=20.7%, F_out=48.2%, WTV=0.162
- **Timing env**: `timing_env` conda env (Python 3.11, torch 2.3.1+cu121, bitsandbytes 0.49.2,
  transformers 4.46.3, accelerate 1.13.0) — required for int8/nf4/fp4 on V100 (sm_70).
  bitsandbytes 0.44+ requires Turing (sm_75+) for speed; on Volta all quant modes are slower
  than fp16 (no int8 TCs). Use `timing_env` for any future quantization timing runs.

---

Two older papers (kept for reference):

**`paper_kv_faithfulness.tex`** — Prior primary paper (LaTeX source). KV cache compression faithfulness.
**NOTE (Sep 2026): KL numbers for unrotated methods are under revision** — see "Position-ID bug in
get_comp_log_probs" below. The "27× KL improvement" finding was an artifact of wrong decode
positions in TF eval. Corrected 65% reruns are in progress; paper conclusions may change
significantly. Compile with XeLaTeX (requires fontspec + unicode-math).

**`paper_kv_short.tex`** — Standalone short-paper version (LaTeX source). As of Aug 2026,
this is edited directly — do NOT regenerate from `build_short_paper.py`. The generator
is kept for reference but is no longer used. Compile with XeLaTeX.

**`paper_phrase_compression.md`** — Base for future phrase compression paper. Contains all
phr128/phr160 content, §7 Phrase-Based Context Compression, and the TTFT comparison. Not the
active submission.

Branch: `kvpress-impl`
Models: `meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.3`
Data: `lb_data_raw/data/*.jsonl` (16 LongBench tasks, n=200 for gov_report/multi_news, n=100 others)

## Key methods (as they appear in the paper)

| Name in paper | Method string | Notes |
|---|---|---|
| Naive | `naive_65pct` / `naive_35pct` etc. | Prompt truncation, head_frac=0.10 |
| phr160 | `chunk_word160_t25` | 160-tok phrases, 25% tail, word overlap scoring |
| phr128 | `chunk_word128_t20` | 128-tok phrases, 20% tail, word overlap scoring |
| SnapKV | `snapkv_press` / `snapkv_press_f35` etc. | kvpress SnapKVPress, post-prefill eviction |
| SnapKV+rot | `snapkv_rerotated` / `snapkv_rerotated_f35` etc. | SnapKV + KeyRerotationPress |
| PyramidKV | `pyramidkv` / `pyramidkv_f35` etc. | kvpress PyramidKVPress |
| Pyr+rot | `pyramidkv_rerotated` / `pyramidkv_rerotated_f35` etc. | PyramidKV + PyramidKVRerotationPress (per-layer budget preserved) |
| Streaming | `streaming_rerotated` / `streaming_rerotated_f35` etc. | kvpress KeyRerotationPress (corrected) |

SnapKV-Select (`snapkv_select`) is a diagnostic tool only — §6.2 only.

**RADAR methods** (implemented in `kl_faith_eval_ystar.py`, dropped from paper — selection irrelevance claim removed):
| Name | Method string | Notes |
|---|---|---|
| RADAR pre-rope | `radar_pre_press` / `_f50` / `_f35` | Pre-RoPE max-dot scoring, no rerotation |
| RADAR post-rope | `radar_post_press` / `_f50` / `_f35` | Post-RoPE max-dot scoring, no rerotation |
| RADAR pre+rot | `radar_pre_rerotated` / `_f50` / `_f35` | Pre-RoPE scoring + KeyRerotationPress |
| RADAR post+rot | `radar_post_rerotated` / `_f50` / `_f35` | Post-RoPE scoring + KeyRerotationPress |

Rate suffix convention: no suffix = 65%, `_f50` = 50%, `_f35` = 35%. **f40 dropped from paper.**

## Eval harnesses

- `gt_eval_compression.py` — Ground-truth LongBench accuracy (full generation). Resumable checkpoint
  keyed by `task|idx|method`. Output dirs under `lb_results_base/gt_*/`.
  **IMPORTANT**: `generate_rerotated()` (added Jul 2026) handles KeyRerotationPress methods AND
  `PyramidKVRerotationPress`. Without it, decode position IDs are T+1, T+2, ... instead of
  M+1, M+2, ..., causing degenerate "In In In..." output. KL eval (teacher-forced) is NOT affected.
  **For `PyramidKVRerotationPress`**: right-aligned re-rotation maps each layer's keys to
  `[T−n_kept, T)`, so all layers share endpoint T−1 and decode begins at T (matching the full
  model). `generate_rerotated()` uses `M = T` for `PyramidKVRerotationPress` instances. GT
  results for Pyr+rot with right-aligned implementation are valid.
- `kl_faith_eval_ystar.py` — KL faithfulness using y* shared prefix (teacher-forced). All
  `_KVPRESS_METHODS` defined here including rerotated variants.
  **IMPORTANT (Sep 2026 fix)**: `get_comp_log_probs` previously let Llama infer
  `cache_position = kv.get_seq_length() = n_kept` for unrotated presses during TF decode.
  `model.generate()` (used by FG eval) instead inherits `cache_position = T` from the prefill.
  The mismatch inflated TF KL for unrotated methods (window keys at positions > n_kept get wrong
  negative relative distances). Fixed: all presses except `KeyRerotationPress` now receive
  `cache_position = [T + t]` explicitly. `KeyRerotationPress` is correct at `n_kept` because
  re-rotation maps all keys to `[0, n_kept)`. KL data for unrotated methods (SnapKV, Pyr,
  Streaming) at all rates is invalid and must be recomputed.
- `kl_faith_eval.py` — Core configs (METHOD_CONFIGS, CHUNK_CONFIGS). Imported by both above.
- `longbench_eval.py` — Scoring functions. `qa_f1_score()` used for F_out computation.
- `queue_runner.sh` — File-based job queue. Reads `lb_results_base/queue.txt`, runs first
  non-comment line, removes it, repeats. Edit queue.txt live to reorder/add jobs.
- `time_quant.py` — Timing benchmark for fp16/int8/nf4/fp4 (and kvpress modes if env supports
  it). Output: `lb_results_base/timing_quant.json`. Run with `timing_env` conda env.
  Modes: `fp16`, `int8`, `nf4`, `fp4`, `snapkv_50`, `snapkv_65`, `snapkv_rot_50`, etc.
- `run_timing_quant.sh` — Sequential launcher for all timing modes via `timing_env`.

## Key data files

| File | Contents |
|---|---|
| `lb_results_base/checkpoint.json` | Llama: full, naive, snapkv, streaming, etc. All 16 tasks, n≥100 |
| `lb_results_base/gt_comp/checkpoint.json` | phr128/phr160 + snapkv/radar at 50/40/35%, 9 tasks, n=100 |
| `lb_results_base/gt_comp_remaining/checkpoint.json` | Same methods, remaining 7 tasks, n=100 |
| `lb_results_base/gt_pyramidkv/checkpoint.json` | pyramidkv (65%), all 16 tasks, n=100 |
| `lb_results_base/gt_pyramidkv_comp/checkpoint.json` | pyramidkv at f50/f40/f35, all 16 tasks, n=100 |
| `lb_results_base/gt_mistral_table/checkpoint.json` | Mistral: old pcfg snapkv/streaming, pyramidkv, 65%, n=100 |
| `lb_results_base/kl_ystar_tables_v3.json` | KL for prompt-construction + old snapkv/streaming, all 16 tasks, n=100 |
| `lb_results_base/kl_ystar_pyramidkv_all_v2.json` | KL for pyramidkv at all rates, all 16 tasks, n=100 — ⚠ ALL RATES INVALID (pos-ID bug) |
| `lb_results_base/ystar_cache_v3.pt` | Cached y* tokens + log_p_full for all 16 tasks, n=100 (Llama) |
| `lb_results_base/ystar_cache_mistral.pt` | Same for Mistral |
| `lb_results_base/kl_mechanism_llama_f65.json` | KL: snapkv_press (⚠ INVALID — pos-ID bug) + streaming_rerotated ✓, Llama 65% |
| `lb_results_base/kl_mechanism_llama_f50.json` | Same at 50% — snapkv_press ⚠ INVALID |
| `lb_results_base/kl_mechanism_llama_f35.json` | Same at 35% — snapkv_press ⚠ INVALID |
| `lb_results_base/kl_mechanism_mistral_f*.json` | Same for Mistral — snapkv_press ⚠ INVALID at all rates |
| `lb_results_base/kl_unrotated_corrected_llama_f65.json` | Corrected KL: snapkv_press + pyramidkv + streaming_press, Llama 65% (in progress) |
| `lb_results_base/kl_unrotated_corrected_mistral_f65.json` | Same for Mistral (queued) |
| `lb_results_base/gt_mechanism_llama_f65/checkpoint.json` | GT: snapkv_press ✓, streaming_rerotated ✓ |
| `lb_results_base/gt_mechanism_llama_f50/checkpoint.json` | GT: snapkv_press ✓, streaming_rerotated ✓ |
| `lb_results_base/gt_mechanism_llama_f35/checkpoint.json` | GT: snapkv_press ✓, streaming_rerotated ✓ |
| `lb_results_base/gt_mechanism_mistral_f65/checkpoint.json` | GT: snapkv_press ✓, streaming_rerotated ✓ |
| `lb_results_base/gt_mechanism_mistral_f50/checkpoint.json` | GT: snapkv_press ✓, streaming_rerotated ✓ |
| `lb_results_base/gt_mechanism_mistral_f35/checkpoint.json` | GT: snapkv_press ✓, streaming_rerotated ✓ |
| `lb_results_base/kl_instruct_pilot.json` | KL for snapkv_press + snapkv_rerotated + streaming_rerotated on Llama-3.1-8B-Instruct, 65%, 6 tasks, n=100 ✓ |
| `lb_results_base/ystar_cache_instruct.pt` | Cached y* tokens + log_p_full for Instruct model, 6 tasks, n=100 |
| `lb_results_base/ystar_instruct_llama.pt` | Cached y* tokens + log_p_full for Instruct model, 6 tasks, n=100 (used by b256/b1024 evals) |
| `lb_results_base/kl_instruct_llama_b256.json` | KL: all methods, Llama-3.1-8B-Instruct, budget=256, ws=8 (snap/pyr), ws=32 (streaming/naive), 6 tasks, n=100 ✓ |
| `lb_results_base/gt_instruct_llama_b256/checkpoint.json` | GT: all methods, Llama-3.1-8B-Instruct, budget=256, ws=8, 16 tasks, n=100 ✓ |
| `lb_results_base/perstep_kl_rerotated.json` | Per-step KL for snapkv_rerotated + pyramidkv_rerotated on gov_report, n=31, 512 steps (used in Fig 5) |
| `lb_results_base/timing_quant.json` | TTFT + TPT for fp16/int8/nf4/fp4, all 16 tasks, n=20/task (IO V100-32GB, timing_env) ✓ |

## Completed data

**KL (Llama):**
- `kl_snapkv_rerotated.json` — 65%, all 16 tasks ✓ (mean KL=0.043)
- `kl_snapkv_rerotated_f50.json` — 50% ✓ (mean KL=0.077)
- `kl_snapkv_rerotated_f35.json` — 35% ✓ (mean KL=0.124)
- `kl_snapkv_rerotated_f40.json` — 40% ✓ (f40 dropped from paper)
- `kl_pyramidkv_rerotated.json` — 65%, all 16 tasks ✓ (mean KL=0.047; right-aligned)
- `kl_pyramidkv_rerotated_f50.json` — 50%, all 16 tasks ✓ (mean KL=0.096; pyramid at window_size floor)
- `kl_pyramidkv_rerotated_f35.json` — 35%, all 16 tasks ✓ (mean KL=0.124; budget collapse → ties SnapKV+rot)
- `gap_structure.json` — 4 geometries × 4 presentations, 6 tasks, n=20 ✓
- `kl_instruct_pilot.json` — Llama-3.1-8B-Instruct, 65%, 6 tasks, n=100 ✓ (snapkv_press=0.94, snapkv_rerotated=0.039, 24×; cited in §5.2)
- `kl_instruct_llama_b256.json` — Llama-3.1-8B-Instruct, budget=256, 6 tasks, n=100 ✓ (snapkv=0.769, snapkv_rot=0.352, pyramidkv=0.882, pyramidkv_rot=0.385, streaming=1.133, streaming_rot=0.736, naive=2.003)

**KL (Mistral):**
- `kl_snapkv_rerotated_mistral.json` — 65%, all 16 tasks ✓ (mean KL=0.030)
- `kl_snapkv_rerotated_mistral_f50.json` — 50% ✓ (mean KL=0.058)
- `kl_snapkv_rerotated_mistral_f35.json` — 35% ✓ (mean KL=0.096)
- `kl_pyramidkv_rerotated_mistral.json` — 65%, all 16 tasks ✓ (mean KL=0.034; matches Llama pattern: 0.034 vs SnapKV+rot 0.030)
- `kl_pyramidkv_rerotated_mistral_f50.json` — 50%, all 16 tasks ✓ (mean KL=0.079)
- `kl_pyramidkv_rerotated_mistral_f35.json` — 35%, all 16 tasks ✓ (mean KL=0.096; ties SnapKV+rot exactly on all 16 tasks — budget collapse confirmed on Mistral)

**GT (Llama):**
- `gt_snapkv_rerotated/` — 65%, all 16 tasks ✓ (1600/1600; position-ID fix applied)
- `gt_snapkv_rerotated_f50/` — 50%, all 16 tasks ✓ (1600/1600)
- `gt_snapkv_rerotated_f35/` — 35%, all 16 tasks ✓ (1600/1600)
- `gt_pyramidkv_rerotated/` — 65%, all 16 tasks ✓ (1600/1600; right-aligned re-rotation; F_out avg=71.6%)
- `gt_pyramidkv_rerotated_f50/` — 50%, all 16 tasks ✓ (1600/1600; F_out avg=61.3%)
- `gt_pyramidkv_rerotated_f35/` — 35%, all 16 tasks ✓ (1600/1600; F_out avg=63.0%)

**GT (Mistral):**
- `gt_snapkv_rerotated_mistral/` — 65% ✓ (1600/1600; avg F_out=78.2, avg GT=22.8)
- `gt_snapkv_rerotated_mistral_f50/` — 50% ✓ (1600/1600; avg F_out=74.3, avg GT=22.7)
- `gt_snapkv_rerotated_mistral_f35/` — 35% ✓ (1600/1600; avg F_out=70.1, avg GT=22.3)
- `gt_pyramidkv_rerotated_mistral/` — 65% ✓ (1600/1600; avg F_out=77.0, avg GT=22.9)
- `gt_pyramidkv_rerotated_mistral_f50/` — 50% ✓ (1600/1600; avg F_out=66.5, avg GT=22.1)
- `gt_pyramidkv_rerotated_mistral_f35/` — 35% ✓ (1600/1600; avg F_out=70.0, avg GT=22.3)

## Currently running

**Corrected KL reruns (65%, unrotated methods — pos-ID bug fix):**
- `kl_unrotated_corrected_llama_f65.json` — snapkv_press + pyramidkv + streaming_press, Llama, 16 tasks n=100 (running)
- `kl_unrotated_corrected_mistral_f65.json` — same for Mistral (queued after Llama)
- Once complete: evaluate new Tab:t3 numbers before deciding whether to rerun 50%/35% and instruct evals

**Llama-3.1-8B-Instruct — all complete (all 16 tasks):**
- `kl_instruct_llama_b256.json` ✓ (6 tasks, original; numbers cited in §9)
- `kl_instruct_llama_b1024.json` ✓ (16 tasks; snapkv_rot=0.146, snapkv=0.648, pyr=0.652, pyr_rot=0.174)
- `gt_instruct_llama_b256/checkpoint.json` ✓ (16 tasks, 100/100)
- `gt_instruct_llama_b1024/checkpoint.json` ✓ (16 tasks, 100/100)

**Mistral-7B-Instruct-v0.3 — all complete:**
1. `kl_instruct_mistral_b256.json` — **complete** (all 16 tasks). Mean KL: snapkv=1.912, snapkv_rot=0.614, pyr=1.872, pyr_rot=0.689, streaming=2.076, streaming_rot=1.207, naive=2.561 → Tab D7
2. `gt_instruct_mistral_b256/` — **complete** (all 16 tasks, 800 entries/task) → Tab D8 (F_out, verified correct), Tab D9 (GT, corrected Aug 2026: PassageCount/LCC/RepoBench-P were wrong). Avg GT: Full=32.8, SnapKV=31.3, Pyr=31.6 (best compressed)
3. `kl_instruct_mistral_b1024.json` — **complete** (all 16 tasks). Mean KL: snapkv=1.766, snapkv_rot=0.294, pyr=1.596, pyr_rot=0.349, streaming=1.912, streaming_rot=0.894, naive=1.532 → Tab D10 (SnapKV+rot leads all 16 tasks)
4. `gt_instruct_mistral_b1024/` — **complete** (all 16 tasks, 100/100). Avg F_out: Naive=36.8, Streaming=43.3, Strm+rot=42.8, SnapKV=55.2, SnapKV+rot=53.5, Pyr=54.9, Pyr+rot=52.6 → Tab D11. Avg GT: Full=28.9, Naive=20.9, Streaming=26.0, Strm+rot=25.8, SnapKV=32.2, SnapKV+rot=31.5, Pyr=32.1, Pyr+rot=31.5 → Tab D12. Notable: compressed selection methods (32.2%) exceed Full (28.9%) — focused-context effect on TREC/TriviaQA/SAMSum.

## Key empirical results (Llama, F_out macro over 16 tasks)

| Method | 65% | 50% | 35% |
|---|---|---|---|
| Pyr (no rot) | 79.1 | 64.2 | 66.9 |
| SnapKV (no rot) | 78.5 | 73.2 | 66.8 |
| SnapKV+rot | 71.1 | 67.8 | 63.0 |
| Pyr+rot | 71.6 | 61.3 | 63.0 |
| Naive | 68.6 | 52.1 | 46.9 |
| Streaming (corrected) | 61.2 | 56.4 | 51.8 |
| phr128 | 54.5 | 52.8 | 48.6 |

## Paper structure notes (paper_kv_short.tex)

Restructured Sep 2026. Edited directly — do NOT regenerate from `build_short_paper.py`.

**Method naming in short paper**: "Streaming" = bare StreamingLLMPress (no re-rotation, added as explicit
unrotated baseline). "Str+rot" = StreamingLLMPress + KeyRerotationPress (kvpress-prescribed config).
All rotated variants labelled *+rot throughout. No "Strm+rot" — normalized to "Str+rot".

**Section structure (Sep 2026, updated Sep 2026):**
- §1 Introduction
- §2 Background and Related Work
- §3 Faithfulness Metrics (§3.1 Why GT Falls Short, §3.2 KL Faithfulness, §3.3 Output Faithfulness)
- §4 Experiments:
  - §4.1 Setup: opens with 4 paragraphs on kvpress v0.5.4, re-rotation (doc quote), Streaming
    post-prefill departure, PyramidKV right-aligned re-rotation; then Benchmark/Models/Hyperparameters/
    Methods table. tab:instruct-gt removed — merged into tab:gt-allrates.
  - §4.2 Ground-Truth Results: tab:gt-allrates (base+instruct merged, all rates/budgets both models)
  - §4.3 KL Faithfulness: tab:t3 (base+instruct merged). Prose: universal SnapKV+rot finding +
    Pyr+rot 35%/50% story + narrowing-advantage trend. No specific ratios or per-model breakdowns.
  - §4.4 Output Faithfulness: tab:t4 (base+instruct merged). Prose: SnapKV/Pyr lead pattern +
    35% convergence + re-rotated ordering + Naive failure at extreme budgets + KL/F_out inversion closing.
- §5 Structural Corruption in KV Cache Pruning (mechanistic only — §5.1–§5.3):
  - §5.1 The Mechanism: 3 paragraphs — name two problems (gaps + positional scatter), define
    enrichment + prompt-construction tradeoff, re-rotation fixing positional problem + tension.
    Figure fig:rope-displacement retained. "enrichment" defined on first use, scoped to §§5–6.
  - §5.2 Empirical Evidence: ROG vs SnapKV vs SnapKV-Select (tab:t1). ROG paragraph uses
    like/unlike contrast with SnapKV-Select. Results paragraph 3 sentences.
  - §5.3 Synthetic Gap-Structure Analysis: 4 geometries × 3 presentations (gapless/evicted/rerotated),
    tab:t2. Ends with prediction paragraph (§4.3 confirms).
- §6 Metric Inversion (NEW Sep 2026 — explains F_out/KL inversion; was §5.4–§5.5):
  - §6.1 First-Token Advantage: explains why all post-prefill methods produce identical first token;
    mechanistic confirmation via tab:rog (ROG vs SnapKV, 2 rows). Str+rot removed from table and prose.
  - §6.2 Output-Length Effects: tab:t5 (F_out short/long, 5 rows — no Str+rot), tab:t6 (KL
    short/long, 4 rows — no Str+rot), tab:t7 (long-form F_out by rate, SnapKV+PyramidKV only),
    per-step KL figure. Str+rot paragraph removed. Decode-position argument replaced with
    selection-policy argument (SnapKV+rot and Pyr+rot identical profiles → re-rotation drives change).
- §7 Inference Performance (was §6):
  - §7.1 Base Model Timing: TTFT (tab:ttft) + TPT discussion
  - §7.2 Instruct Model Timing at Extreme Budgets: tab:instruct-timing (with Avg column)
  - §7.3 Faithfulness by Output Length: tab:base-kl-shortlong, tab:base-fout-shortlong,
    tab:instruct-kl-shortlong, tab:instruct-fout-shortlong. §6.2 provides 65%-only baseline; §7.3 extends to 50%/35%.
  - §7.4 Deployment Implications
- §8 Conclusion (was §7)
- Appendix A: KL per task; Appendix B: GT per task; Appendix C: F_out per task

**tab:base-kl-shortlong** (§7.3): Base model KL short/long at 65%/50%/35% (all 6 methods).
Key: SnapKV short=1.335/long=0.697 at 65% (worse on short); SnapKV+rot short=0.012/long=0.124 (near-zero on short).

**tab:base-fout-shortlong** (§7.3): Base model F_out short/long at 65%/50%/35% (all 6 methods).
Key: SnapKV short=87.7/long=54.7 at 65% (30-pt gap); Naive short=72.8/long=57.6 (15-pt gap).

**tab:instruct-timing** (§7.2): Includes Avg (ms) column = weighted mean over n_short=762, n_long=838.

**tab:instruct-fout** (§4.4): NEW table added Sep 2026 from appendix averages.
Llama b=256: Naive=24.9, Streaming=56.0, Str+rot=56.1, SnapKV=72.0, SnapKV+rot=69.4, Pyr=71.1, Pyr+rot=68.9
Llama b=1024: Naive=37.0, Streaming=62.2, Str+rot=62.0, SnapKV=81.9, SnapKV+rot=79.5, Pyr=81.8, Pyr+rot=79.0
Mistral b=256: Naive=25.7, SnapKV=63.9, SnapKV+rot=61.3, Pyr=63.0, Pyr+rot=60.9
Mistral b=1024: Naive=36.8, SnapKV=55.2, SnapKV+rot=53.5, Pyr=54.9, Pyr+rot=52.6

## Paper structure notes (paper_kv_faithfulness.tex)

Paper split complete as of Jul 2026. `paper_kv_faithfulness.tex` is the active submission.
Section numbering: §1–§6 unchanged, §7 Main Experiments, §8 Why Post-Prefill KV Eviction...,
§9 High-Compression Results on Instruction-Tuned Model, §10 Conclusion.
"post-hoc" replaced with "post-prefill" throughout.

- §5.2: KL faithfulness metric. Includes Instruct model generalization paragraph: Llama-3.1-8B-Instruct
  reproduces base model finding (snapkv_press 0.94→0.039 nats, 24×) on same 6 tasks (`kl_instruct_pilot.json`).
- §6.1: Mechanism section restructured as itemize list (prefill enrichment / gap corruption / positional
  misalignment). Notes that re-rotation creates tension with pre-eviction enrichment.
- §6.2: SnapKV-Select diagnostic (KL only). Only place Sel appears. Includes explanation of why ROG
  (recompute-over-gaps) doesn't show rotation damage: without enrichment, scattered positions cause
  limited harm; enrichment × scatter interaction is what makes SnapKV catastrophic.
- §6.3: Synthetic gap structure table — 4 geometries × 3 presentations (gapless/evicted/rerotated).
  **Gapped presentation removed** (evaluation bug: y* tokens were evicted from KV cache during
  single-pass eval, inflating KL). Tab:t2 has 7 columns. Ends with prediction: SnapKV should
  benefit enormously from re-rotation; Streaming should see a meaningfully smaller gain. §7.2 confirms.
- §6.4: **Removed** — content absorbed into §7.2.
- §7.1: Setup (models, benchmark, methods table).
- §7.2: KL Faithfulness main results (Tab:t3). SnapKV+rot leads at every rate on both models.
  Right-aligned re-rotation explanation for PyramidKV (naive [0,n_kept) is inconsistent across
  layers; [T−n_kept,T) fixes it). Pyr+rot three-rate story. Streaming improvement table (Tab:t4-ish);
  value-corruption explanation for why Streaming trails SnapKV+rot after re-rotation. Confirms §6.3 predictions.
- §7.3: Output Faithfulness (F_out) results.
- §7.4: Inference Performance (TTFT / TPT).
- §8: First-token advantage mechanism; §8.1 short/long F_out breakdown (Table 5), KL by output length
  (Table 6), long-form F_out cross-rate (Table 7). Concludes with deployment implications.
- §9: High-Compression Results on an Instruction-Tuned Model — Llama-3.1-8B-Instruct at budgets 256
  and 1024 tokens. Four subsections: why moderate compression is more informative; instruct output
  style amplifies first-token advantage (F_out useless at extreme compression); SnapKV+rot best at
  every budget (KL: 0.352 at b=256, 0.146 at b=1024); deployment perspective with short/long
  F_out and KL tables (Tab:instruct-fout-shortlong, Tab:instruct-kl-shortlong) and timing table
  (Tab:instruct-timing). Mistral-Instruct results noted as pending. Appendix D has per-task results.
- §10: Conclusion — metric inversion (Pyr/SnapKV best F_out, worst KL), 27× KL improvement from
  re-rotation, Pyr+rot cross-layer disparity explanation, generalization claims, operational message.
- KL metric uses y* shared prefix (fixed path-dependence flaw); see `kl_faith_eval_ystar.py`.

## Data validity note

**Position-ID bug in get_comp_log_probs (discovered Sep 2026):**
`model.generate()` inherits `cache_position = T` (original prompt length) for decode step 0 from
the prefill. Manual TF decode in `get_comp_log_probs` did NOT pass explicit `cache_position`,
causing Llama to infer `n_kept` (compressed cache size) instead. For unrotated methods (SnapKV,
PyramidKV, Streaming), many retained keys sit at original positions > n_kept (especially the
window tokens near position T-1), giving them wrong negative relative positions under RoPE.
This inflated TF KL by ~100× for unrotated methods. Fixed in `get_comp_log_probs`: all presses
except `KeyRerotationPress` now receive `cache_position = [T + t]` explicitly.

**Affected (KL data INVALID, must recompute):**
- `kl_mechanism_llama/mistral_f*.json` — snapkv_press columns at all 3 rates
- `kl_ystar_pyramidkv_all_v2.json` — all rates
- `kl_streaming_press_f65/f50f35.json` + Mistral equivalents
- `kl_instruct_pilot.json` — snapkv_press row
- `kl_instruct_llama_b256.json`, `kl_instruct_mistral_b256.json` — snapkv/pyr/streaming rows
- `kl_instruct_llama_b1024.json`, `kl_instruct_mistral_b1024.json` — same
- `kl_ystar_mistral.json` — pyramidkv column

**Unaffected (KL data valid):**
- All `*_rerotated*` files (KeyRerotationPress: n_kept is correct after re-rotation)
- `kl_snapkv_rerotated*.json`, `kl_pyramidkv_rerotated*.json` — valid ✓
- `kl_mechanism_*/streaming_rerotated` columns — valid ✓
- All pcfg-based methods (naive, old snapkv/streaming in kl_ystar_tables_v3.json) — use
  single-pass path, unaffected ✓
- All **GT** data — `model.generate()` uses correct positions, unaffected ✓

All **GT** data is valid — `model.generate()` uses correct positions, unaffected by this bug.

**GT data**: `generate_rerotated()` fix applied Jul 2026. All KeyRerotationPress GT checkpoints
created before the fix are invalid. Affected checkpoints have been purged and re-run:
- `gt_snapkv_rerotated*/` — purged and re-run ✓
- `gt_mechanism_*/` — streaming_rerotated entries purged and re-run ✓

**§4 paper GT tables fixed (Jul 2026)**: The §4 Streaming columns for both Llama and Mistral were
populated from pre-fix data (near-zeros on QA tasks; Llama avg=18.5, Mistral avg=17.8). Updated
to valid re-run values from `gt_mechanism_*/` checkpoints (Llama=23.7, Mistral=22.9). Bolding
corrected: Streaming now leads on NarrativeQA (both models), TriviaQA/SAMSum (Mistral),
SAMSum/2WikiMQA (Llama). The "nearly zeroing out fact-retrieval" claim in §4 narrative was
removed — it was based on corrupted output.

**PyramidKVRerotationPress fix (Jul 2026)**: `KeyRerotationPress(PyramidKVPress)` silently used
uniform budget (bypassed `get_layer_budget()`), making it identical to SnapKV+rot. Fixed by
`PyramidKVRerotationPress` subclass in `kl_faith_eval_ystar.py` that calls `get_layer_budget()`.
Right-aligned re-rotation (`[T−n_kept, T)` per layer) ensures all layers share endpoint T−1 and
decode begins at T — GT generation is valid for all tasks at all retention rates. Old
left-aligned `kl_pyramidkv_rerotated*.json` and `gt_pyramidkv_rerotated*/checkpoint.json` purged
and re-run with the right-aligned implementation.

`diagnose_distribution.py` (untracked) has a head-truncation bug — NOT used for paper tables.

## LaTeX formatting state (Aug 2026)

`paper_kv_faithfulness.tex` has been reformatted for arXiv single-column submission:

- **Layout**: Single-column (`\documentclass[10pt,letterpaper]{article}`); abstract uses `\normalsize`
- **Table placement**: All tables non-floating (`[H]` via `float` package); all `table*` converted to `table` (fixes label registration with `[H]`)
- **Paired tables**: All Llama/Mistral table pairs merged into a single float using `minipage` side-by-side layout with one shared caption and one footnote below the table (outside `\caption{}`)
- **Tab:t1** (§6.2, four-configuration KL): booktabs style — `\toprule`/`\midrule`/`\bottomrule`, no `|` vertical rules, no `\hline` between rows
- **Tab:methods** (§5): `p{}` column spec with description column at 62% of `\textwidth` (no wrapping)
- **Tab:t7** (§8.1): transposed — rates as rows, methods as columns with `\multicolumn`/`\cmidrule` grouped headers (SnapKV / PyramidKV)
- **Hyperparameters paragraph**: wrapped in `\begin{sloppypar}...\end{sloppypar}` to handle long `\texttt{}` sequences
- **Appendices**: `\clearpage` before Appendix B and Appendix C

## Paper edits completed (Aug 2026 session)

All edits are in `paper_kv_faithfulness.tex` on branch `kvpress-impl`.

**Three inline figures added** (commit 906a1e9):
- §5.2: TikZ eval-setup fork diagram (full model → y* → two teacher-forced branches → F_KL box)
- §6.1: TikZ RoPE displacement schematic (post-eviction strip with Δ=4 gap vs re-rotated compact Δ=1)
- §8.1: pgfplots per-step KL trajectory (PyramidKV solid red, SnapKV dashed blue, Naive dotted green; 50-step rolling mean over gov_report, n=32; data from `lb_results_base/perstep_kl_longbench.json`)
- Preamble additions: `\usetikzlibrary{calc}`, `\usepackage{pgfplots}`, `\pgfplotsset{compat=1.18}`

**Forward reference fixes** (commit e795e71): Removed results imported from §8 into §5 and §7. Soft pointers ("§8 investigates...") retained; hard citations of specific results removed.

**Undefined terms and hedging fixes** (commit dbe63c7): Defined RoPE and TTFT on first use in §2; removed hedging on observed data (e.g., "appears to be detracting" → direct).

**§5 restructure and figure** (committed Aug 2026):
- **F1/ROUGE-L figure** (`fig:fout-f1`): TikZ four-panel figure inserted at end of §5.1 fourth bullet. Panels: (a) standard partial overlap, (b) order-blind failure (winner/loser swapped, F1=1.0), (c) robust reordering (F1=1.0, ROUGE-L=0.750 due to LCS), (d) paraphrase blindness (both=0.0). Each panel shows F1 and ROUGE-L calculations inline. Preamble: color defs (`wov@c` green, `wrf@c` amber, `wpr@c` blue), word-box commands `\wov`/`\wrf`/`\wpr`/`\wst`, `\captionsetup{font=small}`.
- **§4 closing paragraph removed**: "Taken at face value, PyramidKV is the clear winner. But in §5 we argue..." — was a forward reference.
- **§5.1 first paragraph**: Last sentence ("We instead ask that question directly...") removed.
- **§5.1 fourth bullet rewritten**: Integrates F1/ROUGE-L failure modes with panel references (b, c, d); itemize split around figure.
- **§5.1 "Low full-model accuracy" bullet third paragraph**: Tightened from ~6 sentences to 3.
- **§5.1 last paragraph deleted**: PyramidKV/SnapKV paragraph that previewed §8 results.
- **§5.2 opener rewritten**: "Ground Truth's failures" → "ground-truth evaluation's failures"; "those chosen by a third party" → "a human-written reference"; filler transition sentence removed; "We believe that the best method... is by using" → "Compression fidelity is best evaluated by...".
- **§5.2 last paragraph trimmed**: Instruct model numbers (0.94→0.039 nats, 24×) and §6.4 forward reference removed; first sentence ("This distinction is what lets a result generalize...as §8 demonstrates") folded into previous paragraph.
- **§5.3 Caveat emptor opener**: Added cross-reference to Figure 1 panels (b) and (d).

**§6.3 / §7 restructure** (committed Aug 2026):
- **Gapped presentation removed** from Tab:t2 and §6.3 prose (evaluation bug: single-pass eval
  evicted y* tokens from KV cache, inflating KL for the gapped condition; ROG in Tab:t1 is unaffected).
- **ROG mechanistic note added to §6.2**: explains enrichment × scatter interaction — scatter alone
  causes limited damage; enrichment makes it catastrophic.
- **§6.4 "Re-rotation Confirms" removed as a section**: content absorbed into §7.2. Right-aligned
  re-rotation explanation and streaming value-corruption explanation now live in §7.2. §7.2 opener
  confirms §6.3 predictions. §6.3 closing now says "§7.2 confirms both predictions."
- **Section renumbering**: §7.4 Output Faithfulness → §7.3; §7.5 Inference Performance → §7.4.
- **Figure 4 caption**: centered via `\captionsetup{justification=centering}` (not `\centering` inside
  `\caption{}`, which broke cross-reference counters).

**§8 short/long definition and Tab:rog** (committed Aug 2026):
- **Short/long defined** at start of §8 intro paragraph (≤90 words / >90 words), before first use.
- **Tab:rog added** (§8 Mechanistic confirmation): 3-row diagnostic table — Recompute-over-gaps,
  SnapKV, Streaming — showing Short/Long F_out. Isolates first-token advantage from geometry effects.
  Caption: "first-token advantage diagnostic (Llama, 65%)".
- **Mechanistic confirmation paragraph** revised to cite Tab:rog instead of inline numbers; still
  references §6.2 (Tab:t1) for the mechanism.
- **"Streaming and the limits" paragraph** cut from ~9 sentences to 4; now cites Tab:rog directly.
- **"Short-answer F_out nevertheless falls" paragraph** moved from §8 body into §8.1 (before "The
  two re-rotated methods" paragraph, where it sets up that discussion naturally).

**TTFT table equalized to n=20** (committed Aug 2026): All methods use the same 20 examples per task (indices from `timing_snap_stream.json`). Naive TTFT from `kl_ystar_timing_sweep.json` phr128 total_ttft; PyramidKV from `timing_kvpress.json`; full-context baseline from `timing_full.json`.
- Full-context baseline: **6425 ms** (was 6348 ms)
- Naive: 2400 / 2082 / 1632 ms at 65/50/35% (was 2464/2139/1666)
- SnapKV: 6621 / 6872 / 6834 ms — unchanged
- Streaming: 6796 / 6750 / 6861 ms — unchanged
- Pyr: 6973 / 7245 / 7276 ms (was 7022/7109/7143)
- Prose overhead ranges: Pyr 9--13%, SnapKV+Streaming +3--7%, Naive cuts 63--75%
- Table footnote: "n=20 examples per task"

**§9 added and Appendix D expanded** (Aug 2026): Full "High-Compression Results on an Instruction-Tuned
Model" section written (Llama-3.1-8B-Instruct, budgets 256 and 1024). All Llama data now complete.
Appendix D tables D1–D6 cover Llama b256 and b1024 (KL, F_out, GT per task). Timing table
(tab:instruct-timing) breaks down short/long wall-clock time by budget. **Known issue**: Table D7
is cited in §9 text ("full per-method breakdown") but does not exist — either add it or fix the
reference. Mistral-Instruct tables (D7+) not yet written; waiting on gt_instruct_mistral_b256
(running) and kl/gt_instruct_mistral_b1024 (queued).

## Instruct eval — interpretation notes (Aug 2026)

§9 is now written. These notes record the reasoning behind the key interpretive choices in that
section.

**Why we started with base model + moderate compression (35–65%)**
This was the right choice. The instruct model at budget=256 (≈5% retention) produces results
that would have been much harder to interpret had we started there:

- **F_out is near-trivially high for selection methods**: At budget=256, snap/pyr/snap+rot/pyr+rot
  all score ≈72–73% F_out across 4 tasks — indistinguishable from each other and comparable to
  the base model's 65% results. This is an artifact of the instruct model's terse output style:
  hotpotqa answers average **3.9 words** (vs 21.7 for the base model at 65%), narrativeqa
  averages **4.5 words** (vs 83.2). With a 4-word answer, the compressed model nearly always
  reproduces the full model's words exactly, regardless of positional fidelity.

- **F_out cannot distinguish rotated from unrotated at b256**: snap vs snap+rot = 72.6 vs 72.7%;
  pyr vs pyr+rot = 72.5 vs 72.0%. Both are within noise. KL clearly separates them: snap_rot
  (0.352) vs snap (0.769) — still a 2.1× improvement from re-rotation at 5% retention (vs 27×
  at 65%). Positional corruption is real at b256; F_out just can't see it.

- **KL is the honest metric at extreme compression for instruct models**: The naive method scores
  2.003 KL (vs 0.352 for snap_rot) despite streaming being worse on F_out (47% vs 72%). The
  task-level pattern is also diagnostic: naive shows highest KL on passage_count and
  passage_retrieval (KL ≈5.8 and 3.8), exactly where block-end truncation is most harmful.

- **Window size matters at extreme budgets**: budget=256 / 32 layers = 8 tokens/layer average.
  window_size=32 (SnapKV paper default) > 8 → PyramidKV budget collapses to uniform SnapKV.
  Must use window_size ≤ average per-layer budget. b256 runs use ws=8 for snap/pyr.
  At budget=1024 (32 tokens/layer average) the pyramid works regardless of ws ≤ 32, so ws=32
  is fine.

- **Re-rotation still helps at 5% retention**: 2.1× KL improvement (snap_rot vs snap at b256).
  Positional corruption is multiplicative with information loss, not additive — fixing it still
  halves KL even when retained keys carry very little signal.

**How to interpret the new section in the paper**
When writing the high-compression instruct results section: lead with KL (honest signal), explain
why F_out appears high (short answers, near-zero surface area for divergence), cite the word-count
numbers as evidence, and note that this reinforces rather than contradicts the KL-first argument.

## Timing notes (Llama-3.1-8B, V100 32GB, fp16)

At 35% retention: ~8s/example per chunk method, ~9s for pyramidkv_f35.
At 65%: ~11s/example. Higher retention = longer budget = slower prefill + generation.
Single GPU — all GT eval runs must be strictly sequential.
