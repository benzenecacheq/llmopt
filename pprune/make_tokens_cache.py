"""
Build a tokens-only y* cache for compress_train.py and extend_ystar_logits.py.

compress_train.py and extend_ystar_logits.py only need entry["tokens"] — not
log_p_full.  Storing log_p_full (n_gen × vocab × fp16) makes the cache 45–64 GB,
which exceeds system RAM.  This script builds a compact alternative (~4 MB) that
covers n=200 examples per task.

Three stages (run sequentially in one pass, freeing RAM between them):

  Stage 1 — extract tokens from an existing full cache (e.g. ystar_cache_v3.pt,
             which covers idx 0–99 for all 16 tasks).  Loads the full cache once,
             keeps only tensors["tokens"], frees the rest.

  Stage 2 — generate tokens for the NEW indices (e.g. idx 100–199) using the
             full model.  No existing large cache is loaded.

  Stage 3 — merge stage-1 and stage-2 output into one combined tokens-only file.

Usage:
    python make_tokens_cache.py \\
        --model  meta-llama/Llama-3.1-8B \\
        --data   lb_data_raw/data \\
        --base   lb_results_base/ystar_cache_v3.pt \\
        --output lb_results_base/ystar_tokens_combined.pt \\
        --n_base 100 \\
        --n_new  200

    # Only run a subset of stages (useful after a crash):
    --stage1_only   just extract tokens from --base → ystar_tokens_base.pt
    --stage2_only   just generate new tokens (skips stage 1 and merge)
    --stage3_only   just merge existing stage-1/2 output files

Intermediate files (same dir as --output):
    ystar_tokens_base.pt   tokens extracted from --base (stage 1 output)
    ystar_tokens_new.pt    tokens generated for new indices (stage 2 output)
"""
import argparse, gc, json, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kl_faith_eval import (
    ENGLISH_TASKS, DATASET2PROMPT, DATASET2MAXLEN,
    DEFAULT_MAX_SEQ_FULL, TASK_MAX_SEQ_FULL,
)
from kl_faith_eval_ystar import generate_ystar, YSTAR_STOP_TOKENS


def save_pt(data: dict, path: Path):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(data, tmp)
    tmp.replace(path)
    print(f"  → saved {len(data)} entries to {path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: extract tokens from full cache
# ---------------------------------------------------------------------------

def stage1_extract(base_path: Path, out_path: Path, tasks: list, n_base: int):
    if out_path.exists():
        existing = torch.load(out_path, map_location="cpu", weights_only=True)
        print(f"Stage 1: {out_path} already exists ({len(existing)} entries) — skipping load.")
        return existing

    print(f"\n=== Stage 1: extracting tokens from {base_path} ===")
    full = torch.load(base_path, map_location="cpu", weights_only=True)
    print(f"  Loaded {len(full)} entries ({base_path.stat().st_size / 1e9:.1f} GB)")

    tokens_only = {}
    for task in tasks:
        for idx in range(n_base):
            key = f"{task}|{idx}"
            if key in full:
                tokens_only[key] = {"tokens": full[key]["tokens"]}

    del full
    gc.collect()
    print(f"  Extracted {len(tokens_only)} token entries, freed full cache.")

    save_pt(tokens_only, out_path)
    return tokens_only


# ---------------------------------------------------------------------------
# Stage 2: generate tokens for new indices
# ---------------------------------------------------------------------------

def stage2_generate(
    model, tokenizer, tasks: list, data_dir: Path,
    n_start: int, n_end: int,
    out_path: Path, device: str,
):
    # Load any progress already saved
    if out_path.exists():
        result = torch.load(out_path, map_location="cpu", weights_only=True)
        print(f"Stage 2: resuming — {len(result)} entries already in {out_path}")
    else:
        result = {}

    # Build list of missing entries
    missing = []
    for task in tasks:
        df = data_dir / f"{task}.jsonl"
        if not df.exists():
            continue
        with open(df) as f:
            n_avail = sum(1 for _ in f)
        for idx in range(n_start, min(n_end, n_avail)):
            if f"{task}|{idx}" not in result:
                missing.append((task, idx))

    if not missing:
        print("Stage 2: nothing to generate.")
        return result

    print(f"\n=== Stage 2: generating tokens for {len(missing)} new entries ===")

    # Pre-load datasets
    datasets = {}
    for task in tasks:
        df = data_dir / f"{task}.jsonl"
        if df.exists():
            with open(df) as f:
                datasets[task] = [json.loads(l) for l in f if l.strip()]

    t0 = time.time()
    for i, (task, idx) in enumerate(missing):
        key = f"{task}|{idx}"
        ex = datasets[task][idx]
        template = DATASET2PROMPT.get(task, "{context}{input}")
        prompt = template.format(
            context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
            input=ex.get("input", "").replace("NEWLINE_CHAR", "\n"),
        )
        full_ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt")
        max_new      = DATASET2MAXLEN.get(task, 64)
        max_seq_full = TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL)

        ystar, _log_p_full, timing = generate_ystar(
            model, full_ids, max_new, max_seq_full, device,
            stop_token_ids=YSTAR_STOP_TOKENS.get(task),
        )

        if ystar is None:
            print(f"  [{i+1}/{len(missing)}] {key}  OOM/empty — skip", flush=True)
            continue

        result[key] = {"tokens": ystar.cpu()}
        save_pt(result, out_path)

        elapsed = time.time() - t0
        eta_s = elapsed / (i + 1) * (len(missing) - i - 1)
        ttft_s = f"  ttft={timing['ttft_ms']:.0f}ms" if timing else ""
        print(
            f"  [{i+1}/{len(missing)}] {key}  n_gen={ystar.shape[0]}{ttft_s}"
            f"  eta={eta_s/60:.0f}min",
            flush=True,
        )

    return result


# ---------------------------------------------------------------------------
# Stage 3: merge
# ---------------------------------------------------------------------------

def stage3_merge(base_tokens: dict, new_tokens: dict, out_path: Path):
    print(f"\n=== Stage 3: merging {len(base_tokens)} + {len(new_tokens)} entries ===")
    combined = {**base_tokens, **new_tokens}
    save_pt(combined, out_path)
    print(f"  Combined: {len(combined)} entries total")
    return combined


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",   default="meta-llama/Llama-3.1-8B")
    p.add_argument("--data",    default="lb_data_raw/data")
    p.add_argument("--base",    default="lb_results_base/ystar_cache_v3.pt",
                   help="Existing full y* cache to extract tokens from (stage 1)")
    p.add_argument("--output",  default="lb_results_base/ystar_tokens_combined.pt")
    p.add_argument("--tasks",   default=",".join(ENGLISH_TASKS))
    p.add_argument("--n_base",  type=int, default=100,
                   help="How many idx to take from --base (0..n_base-1)")
    p.add_argument("--n_new",   type=int, default=200,
                   help="Generate tokens for idx n_base..n_new-1")
    p.add_argument("--stage1_only", action="store_true")
    p.add_argument("--stage2_only", action="store_true")
    p.add_argument("--stage3_only", action="store_true")
    return p.parse_args()


def main():
    args   = parse_args()
    tasks  = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out    = Path(args.output)
    base_tokens_path = out.parent / "ystar_tokens_base.pt"
    new_tokens_path  = out.parent / "ystar_tokens_new.pt"

    run_all = not (args.stage1_only or args.stage2_only or args.stage3_only)

    # Stage 1
    base_tokens = {}
    if run_all or args.stage1_only or args.stage3_only:
        base_tokens = stage1_extract(Path(args.base), base_tokens_path, tasks, args.n_base)

    if args.stage1_only:
        return

    # Stage 2
    new_tokens = {}
    if run_all or args.stage2_only or args.stage3_only:
        if args.stage3_only and new_tokens_path.exists():
            new_tokens = torch.load(new_tokens_path, map_location="cpu", weights_only=True)
            print(f"Stage 2: loaded {len(new_tokens)} entries from {new_tokens_path}")
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"\nLoading model: {args.model}")
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=torch.float16, device_map=device,
            )
            model.eval()
            new_tokens = stage2_generate(
                model, tokenizer, tasks, Path(args.data),
                n_start=args.n_base, n_end=args.n_new,
                out_path=new_tokens_path, device=device,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if args.stage2_only:
        return

    # Stage 3
    if run_all or args.stage3_only:
        if not base_tokens and base_tokens_path.exists():
            base_tokens = torch.load(base_tokens_path, map_location="cpu", weights_only=True)
        stage3_merge(base_tokens, new_tokens, out)

    print("\nDone.")


if __name__ == "__main__":
    main()
