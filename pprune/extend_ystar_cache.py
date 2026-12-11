"""
Extend an existing y* cache to cover more examples per task.

Loads the existing cache, skips already-computed entries, and generates
y* for any (task, idx) that is missing up to --n examples per task.

Usage:
    python extend_ystar_cache.py \
        --model  meta-llama/Llama-3.1-8B \
        --data   lb_data_raw/data \
        --cache  lb_results_base/ystar_cache_v4.pt \
        --n      200
"""
import argparse, json, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kl_faith_eval import (
    ENGLISH_TASKS, DATASET2PROMPT, DATASET2MAXLEN,
    DEFAULT_MAX_SEQ_FULL, TASK_MAX_SEQ_FULL,
)
from kl_faith_eval_ystar import (
    load_ystar_cache, save_ystar_cache, cache_key,
    generate_ystar, YSTAR_STOP_TOKENS,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",  default="meta-llama/Llama-3.1-8B")
    p.add_argument("--data",   default="lb_data_raw/data")
    p.add_argument("--cache",  default="lb_results_base/ystar_cache_v4.pt")
    p.add_argument("--tasks",  default=",".join(ENGLISH_TASKS))
    p.add_argument("--n",      type=int, default=200)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tasks  = [t.strip() for t in args.tasks.split(",") if t.strip()]
    cache_path = Path(args.cache)
    data_dir   = Path(args.data)

    cache = load_ystar_cache(cache_path)
    print(f"Loaded cache: {len(cache)} entries from {cache_path}")

    # Summarise what's missing
    missing = []
    for task in tasks:
        df = data_dir / f"{task}.jsonl"
        if not df.exists():
            continue
        with open(df) as f:
            n_avail = sum(1 for _ in f)
        n_target = min(args.n, n_avail)
        for idx in range(n_target):
            if cache_key(task, idx) not in cache:
                missing.append((task, idx))

    print(f"Missing entries: {len(missing)}")
    if not missing:
        print("Nothing to do.")
        return

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

    # Pre-load datasets
    datasets = {}
    for task in tasks:
        df = data_dir / f"{task}.jsonl"
        if df.exists():
            with open(df) as f:
                datasets[task] = [json.loads(l) for l in f if l.strip()]

    t0 = time.time()
    for i, (task, idx) in enumerate(missing):
        key = cache_key(task, idx)
        ex = datasets[task][idx]
        template = DATASET2PROMPT.get(task, "{context}{input}")
        prompt = template.format(
            context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
            input=ex.get("input", "").replace("NEWLINE_CHAR", "\n"),
        )
        full_ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt")
        max_new      = DATASET2MAXLEN.get(task, 64)
        max_seq_full = TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL)

        ystar, log_p_full, timing = generate_ystar(
            model, full_ids, max_new, max_seq_full, device,
            stop_token_ids=YSTAR_STOP_TOKENS.get(task),
        )

        if ystar is None:
            print(f"  [{i+1}/{len(missing)}] {key}  OOM/empty — skip", flush=True)
            continue

        cache[key] = {
            "tokens":     ystar.cpu(),
            "log_p_full": log_p_full.cpu().half(),
        }
        save_ystar_cache(cache, cache_path)

        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(missing) - i - 1)
        ttft_s = f"  ttft={timing['ttft_ms']:.0f}ms" if timing else ""
        print(
            f"  [{i+1}/{len(missing)}] {key}  n_gen={ystar.shape[0]}{ttft_s}"
            f"  eta={eta/60:.0f}min",
            flush=True,
        )

    print(f"\nDone. Cache now has {len(cache)} entries.")


if __name__ == "__main__":
    main()
