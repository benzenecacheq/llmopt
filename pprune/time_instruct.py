"""
time_instruct.py
----------------
Measure TTFT and TPT for instruct (or base) models with absolute token budgets.

Creates press instances per-example using make_press() from kl_faith_eval_instruct,
so the retained count is exactly `budget` tokens regardless of prompt length.

Window size defaults to budget // 32 (e.g. 8 for b=256, 32 for b=1024), matching
the per-layer average budget. Override with --window_size.

Results keyed as "<method>_b<budget>" in the output JSON — compatible with
timing_snap_stream.json / timing_kvpress.json layout so tab:ttft columns can be
added directly.

Usage:
    python time_instruct.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --budgets 256,1024 \\
        --methods snapkv,snapkv_rot,pyramidkv,pyramidkv_rot,streaming,streaming_rot,naive,full \\
        --instruct \\
        --n 20 \\
        --output lb_results_base/timing_instruct.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kl_faith_eval import (
    ENGLISH_TASKS,
    TASK_MAX_SEQ_FULL,
    DEFAULT_MAX_SEQ_FULL,
)
from kl_faith_eval_instruct import (
    _INSTRUCT_METHOD_TYPES,
    make_press,
    encode_prompt,
)

# Tasks that match the tab:ttft subset
DEFAULT_TASKS = "2wikimqa,multifieldqa_en,qasper,repobench-p,triviaqa"
DEFAULT_METHODS = "snapkv,snapkv_rot,pyramidkv,pyramidkv_rot,streaming,streaming_rot,naive,full"


def load_task(task: str, data_dir: Path) -> list:
    path = data_dir / f"{task}.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.inference_mode()
def time_one(
    model,
    input_ids: torch.Tensor,
    press,          # None for naive/full (prompt already trimmed)
    device: str,
    n_decode: int = 5,
) -> Optional[dict]:
    """
    Measure TTFT (prefill + optional kvpress compression) and TPT.
    Returns None on OOM.
    """
    ids = input_ids.to(device)
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if press is not None:
            with press(model):
                out = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    use_cache=True,
                )
        else:
            out = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=True,
            )
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000

        kv = out.past_key_values
        del out

        step_ms = []
        next_tok = torch.zeros(1, 1, dtype=torch.long, device=device)
        for _ in range(n_decode):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            step_out = model(input_ids=next_tok, past_key_values=kv, use_cache=True)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts) * 1000)
            next_tok = step_out.logits[0, -1].argmax(keepdim=True).unsqueeze(0)
            kv = step_out.past_key_values
        del kv

        tpt_ms = sum(step_ms) / len(step_ms) if step_ms else None
        return {
            "ttft_ms": ttft_ms,
            "tpt_ms": tpt_ms,
            "n_tokens": ids.shape[1],
        }

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",       default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data_dir",    default="lb_data_raw/data")
    p.add_argument("--output",      default="lb_results_base/timing_instruct.json")
    p.add_argument("--tasks",       default=DEFAULT_TASKS)
    p.add_argument("--methods",     default=DEFAULT_METHODS)
    p.add_argument("--budgets",     default="256,1024",
                   help="Comma-separated list of absolute token budgets")
    p.add_argument("--window_size", type=int, default=None,
                   help="KV window size; defaults to budget//32 per budget")
    p.add_argument("--n",           type=int, default=20,
                   help="Examples per task (indices 0..n-1)")
    p.add_argument("--instruct",    action="store_true", default=True,
                   help="Wrap prompts in chat template (default: True)")
    p.add_argument("--no_instruct", dest="instruct", action="store_false")
    p.add_argument("--device",      default="cuda")
    return p.parse_args()


def main():
    args    = parse_args()
    tasks   = [t.strip() for t in args.tasks.split(",")
               if t.strip() in ENGLISH_TASKS]
    methods = [m.strip() for m in args.methods.split(",")
               if m.strip() in _INSTRUCT_METHOD_TYPES]
    budgets = [int(b.strip()) for b in args.budgets.split(",")]

    if not methods:
        raise SystemExit(f"No valid methods. Choose from: {sorted(_INSTRUCT_METHOD_TYPES)}")
    if not tasks:
        raise SystemExit("No valid tasks.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map=args.device,
    )
    model.eval()

    for budget in budgets:
        ws = args.window_size if args.window_size is not None else max(4, budget // 32)
        print(f"\n{'='*60}")
        print(f"Budget: {budget}  window_size: {ws}")

        for method in methods:
            key = f"{method}_b{budget}"
            print(f"\n{'='*60}\nMethod key: {key}")
            method_results = results.setdefault(key, {})

            for task in tasks:
                dataset      = load_task(task, Path(args.data_dir))
                n_ex         = min(len(dataset), args.n)
                max_seq_full = TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL)
                task_results = method_results.setdefault(task, {})
                done = sum(1 for i in range(n_ex) if str(i) in task_results)
                print(f"\n[{task}]  n={n_ex}  done={done}", flush=True)

                from kl_faith_eval import DATASET2PROMPT
                template = DATASET2PROMPT[task]

                for idx in range(n_ex):
                    if str(idx) in task_results:
                        continue

                    ex     = dataset[idx]
                    prompt = template.format(
                        context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
                        input=ex.get("input",   "").replace("NEWLINE_CHAR", "\n"),
                    )

                    full_ids = encode_prompt(
                        tokenizer, prompt,
                        instruct=args.instruct,
                        max_seq_full=max_seq_full,
                    )
                    T = full_ids.shape[1]

                    if method == "naive":
                        # Truncate to budget tokens (left-truncate to keep recency)
                        input_ids = full_ids[:, -budget:] if T > budget else full_ids
                        press = None
                    elif method == "full":
                        input_ids = full_ids
                        press = None
                    else:
                        input_ids = full_ids
                        press = make_press(method, budget, T, window_size=ws)

                    r = time_one(model, input_ids, press, args.device)
                    if r is None:
                        print(f"  ex={idx}  OOM — skipped", flush=True)
                        task_results[str(idx)] = None
                    else:
                        task_results[str(idx)] = r
                        print(f"  ex={idx:>3}/{n_ex-1}  "
                              f"n_tok={r['n_tokens']:>5}  "
                              f"ttft={r['ttft_ms']:>7.0f}ms  "
                              f"tpt={r['tpt_ms']:>5.1f}ms", flush=True)

                    with open(out_path, "w") as f:
                        json.dump(results, f)

    # Summary table
    print("\n=== instruct timing summary ===")
    for budget in budgets:
        print(f"\n--- budget={budget} ---")
        for method in methods:
            key = f"{method}_b{budget}"
            print(f"\n{key}:")
            print(f"  {'Task':<26}  {'mean ttft_ms':>12}  {'mean tpt_ms':>11}  {'mean n_tok':>10}  {'N':>4}")
            print("  " + "-" * 66)
            for task in tasks:
                rows = [v for v in results.get(key, {}).get(task, {}).values() if v]
                if not rows:
                    continue
                mean_ttft = sum(r["ttft_ms"] for r in rows) / len(rows)
                mean_tpt  = (sum(r["tpt_ms"] for r in rows if r.get("tpt_ms"))
                             / max(1, sum(1 for r in rows if r.get("tpt_ms"))))
                mean_ntok = sum(r["n_tokens"] for r in rows) / len(rows)
                print(f"  {task:<26}  {mean_ttft:>12.0f}  {mean_tpt:>11.1f}  "
                      f"{mean_ntok:>10.0f}  {len(rows):>4}")

    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
