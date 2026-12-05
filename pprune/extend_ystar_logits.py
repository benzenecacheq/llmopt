"""
Extend the y* cache with per-step top-K logits from the full model.
Run once; the output is the fixed training signal for compress_train.py.

For each (task, idx) in the y* cache, runs teacher-forced decoding and
saves the top-K token indices, their log-probabilities, the per-step
entropy of the full distribution, and the log of the tail mass.

Output format (ystar_logits_v1.pt):
  "task|idx" -> {
      "topk_indices":   int32  [n_gen, K]  — indices of top-K tokens
      "topk_log_probs": float16 [n_gen, K]  — log-probs of top-K tokens
      "h_steps":        float16 [n_gen]     — entropy H(p_full) per step (nats)
      "tail_log_prob":  float16 [n_gen]     — log of mass outside top-K
  }

Usage:
    python extend_ystar_logits.py \\
        --model  meta-llama/Llama-3.1-8B \\
        --ystar  lb_results_base/ystar_cache_v3.pt \\
        --data   lb_data_raw/data \\
        --output lb_results_base/ystar_logits_v1.pt \\
        --topk   2048
"""
import argparse, json, time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

from kl_faith_eval import (
    DATASET2PROMPT, DATASET2MAXLEN,
    TASK_MAX_SEQ_FULL, DEFAULT_MAX_SEQ_FULL,
)
from kl_faith_eval_ystar import load_ystar_cache, cache_key

ENGLISH_TASKS = [
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
    "gov_report",  "qmsum",  "multi_news",       "trec",     "triviaqa",  "samsum",
    "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
]


@torch.inference_mode()
def extend_logits(
    model,
    tokenizer,
    ystar_cache: dict,
    data_dir: Path,
    output_path: Path,
    tasks: list,
    topk: int = 2048,
    max_examples: int = 100,
    max_seq: int = 4096,
    device: str = "cuda",
):
    # Load existing output so the job is resumable
    if output_path.exists():
        out = torch.load(output_path, map_location="cpu", weights_only=True)
        print(f"Resuming: {len(out)} entries already in {output_path}")
    else:
        out = {}

    total = sum(
        min(max_examples, sum(1 for _ in open(data_dir / f"{t}.jsonl")))
        for t in tasks
        if (data_dir / f"{t}.jsonl").exists()
    )
    done = 0

    for task in tasks:
        data_file = data_dir / f"{task}.jsonl"
        if not data_file.exists():
            print(f"[{task}] SKIP — no data file")
            continue

        with open(data_file) as f:
            dataset = [json.loads(l) for l in f if l.strip()]

        template     = DATASET2PROMPT.get(task, "{context}{input}")
        max_seq_full = min(max_seq, TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL))
        n_ex         = min(max_examples, len(dataset))

        for idx in range(n_ex):
            key = cache_key(task, idx)
            done += 1

            if key in out:
                continue

            entry = ystar_cache.get(key)
            if entry is None:
                print(f"  [{task}|{idx}] SKIP — not in y* cache")
                continue

            ystar_tokens = entry["tokens"]   # int64 [n_gen]
            n_gen = ystar_tokens.shape[0]

            ex = dataset[idx]
            prompt = template.format(
                context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
                input=ex.get("input",   "").replace("NEWLINE_CHAR", "\n"),
            )
            full_ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt")
            full_ids = full_ids[:, -max_seq_full:].to(device)
            T = full_ids.shape[1]

            # Teacher-forced input: [full_prompt | ystar[:-1]]
            ystar_prefix = ystar_tokens[:-1].unsqueeze(0).to(device)
            input_ids = torch.cat([full_ids, ystar_prefix], dim=1)

            out_model = model(input_ids=input_ids, use_cache=False)
            # Logits at positions [T-1 .. T+n_gen-2] predict ystar[0..n_gen-1]
            logits = out_model.logits[0, T - 1 : T + n_gen - 1]  # [n_gen, V]

            log_probs = F.log_softmax(logits.float(), dim=-1)  # [n_gen, V]

            # Top-K
            topk_res = log_probs.topk(topk, dim=-1)
            topk_indices   = topk_res.indices.cpu().to(torch.int32)
            topk_log_probs = topk_res.values.cpu().to(torch.float16)

            # Per-step entropy of full distribution (from exact full logits)
            p = log_probs.exp()
            h_steps = -(p * log_probs).nan_to_num(0.0).sum(-1)  # [n_gen]
            h_steps = h_steps.cpu().to(torch.float16)

            # Log of probability mass outside top-K
            top_mass = topk_res.values.exp().sum(-1)  # [n_gen]
            tail_p   = (1.0 - top_mass).clamp(min=1e-9)
            tail_log_prob = tail_p.log().cpu().to(torch.float16)

            out[key] = {
                "topk_indices":   topk_indices,
                "topk_log_probs": topk_log_probs,
                "h_steps":        h_steps,
                "tail_log_prob":  tail_log_prob,
            }

            if done % 50 == 0 or done == total:
                # Atomic save
                tmp = output_path.with_suffix(".tmp.pt")
                torch.save(out, tmp)
                tmp.replace(output_path)
                print(f"  [{task}|{idx}] saved ({done}/{total})", flush=True)

    tmp = output_path.with_suffix(".tmp.pt")
    torch.save(out, tmp)
    tmp.replace(output_path)
    print(f"Done. {len(out)} entries -> {output_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",  default="meta-llama/Llama-3.1-8B")
    p.add_argument("--ystar",  default="lb_results_base/ystar_cache_v3.pt")
    p.add_argument("--data",   default="lb_data_raw/data")
    p.add_argument("--output", default="lb_results_base/ystar_logits_v1.pt")
    p.add_argument("--topk",    type=int, default=2048)
    p.add_argument("--max_seq", type=int, default=4096,
                   help="Hard cap on prompt length (avoids OOM on long-doc tasks)")
    p.add_argument("--tasks",  default=",".join(ENGLISH_TASKS))
    p.add_argument("--n",      type=int, default=100)
    return p.parse_args()


def main():
    args   = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tasks  = [t.strip() for t in args.tasks.split(",") if t.strip()]

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

    ystar_cache = torch.load(args.ystar, map_location="cpu", weights_only=True)
    print(f"y* cache: {args.ystar} ({len(ystar_cache)} entries)")

    extend_logits(
        model=model,
        tokenizer=tokenizer,
        ystar_cache=ystar_cache,
        data_dir=Path(args.data),
        output_path=Path(args.output),
        tasks=tasks,
        topk=args.topk,
        max_examples=args.n,
        max_seq=args.max_seq,
        device=device,
    )


if __name__ == "__main__":
    main()
