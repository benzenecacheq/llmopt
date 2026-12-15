"""
time_quant.py
-------------
Measure TTFT and TPT for quantized models (int8, fp16) and optionally SnapKV
compression, so all methods run on the same examples on the same hardware.

TTFT = wall-clock time from start of prefill until the first decode token is ready.
       For quantized models this is just the prefill; for kvpress methods it
       includes the in-place compression step.
TPT  = average wall-clock time per decode step (5 steps, compressed cache).

Output schema matches timing_kvpress.json:
  {mode: {task: {str(idx): {ttft_ms, tpt_ms, n_tokens, compressed_len}}}}

Usage:
    python time_quant.py --mode fp16   --output lb_results_base/timing_quant.json
    python time_quant.py --mode int8   --output lb_results_base/timing_quant.json
    python time_quant.py --mode snapkv_50 --output lb_results_base/timing_quant.json
    python time_quant.py --mode snapkv_65 --output lb_results_base/timing_quant.json
    python time_quant.py --mode snapkv_rot_50 --output lb_results_base/timing_quant.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
# Suppress NVML init failures on systems with driver/library version mismatch
os.environ.setdefault("PYTORCH_NO_CUDA_MEMORY_CACHING", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Disable memory-efficient and flash SDPA paths that can trigger NVML assertion
# on systems where the CUDA driver is present but NVML is unavailable (e.g. DGX).
# Falls back to the math SDPA implementation which doesn't require NVML.
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)

# Inlined from kl_faith_eval to avoid importing llama_pruned (torchvision conflict)
ENGLISH_TASKS = [
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
    "musique", "gov_report", "qmsum", "multi_news", "trec", "triviaqa",
    "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
]

DATASET2PROMPT = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. "
        "Answer the question as concisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\n"
        "Story: {context}\n\n"
        "Now, answer the question based on the story as concisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot be answered based on the "
        "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
        "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Article: {context}\n\n"
        "Answer the question based on the above article as concisely as you can, using a single phrase or "
        "sentence if possible. If the question cannot be answered based on the information in the article, "
        "write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or "
        "\"unanswerable\". Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and "
        "do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary of the report.\n\n"
        "Report:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\n"
        "Transcript:\n{context}\n\n"
        "Now, answer the query based on the above meeting transcript in one or more sentences.\n\n"
        "Query: {input}\nAnswer:"
    ),
    "multi_news": (
        "You are given several news passages. Write a one-page summary of all news.\n\n"
        "News:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary: "
        "The following is a summary of the above news articles:"
    ),
    "trec":    ("Please determine the type of the question below. "
                "Here are some examples of questions.\n\n{context}\n{input}"),
    "triviaqa": ("Answer the question based on the given passage. Only give me the answer and do not output "
                 "any other words. The following are some examples.\n\n{context}\n\n{input}"),
    "samsum":  ("Summarize the dialogue into a few short sentences. "
                "The following are some examples.\n\n{context}\n\n{input}"),
    "passage_count": (
        "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. "
        "Please carefully read these paragraphs and determine how many unique paragraphs there are "
        "after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n"
        "{context}\n\n"
        "Please enter the final count of unique paragraphs after removing duplicates. "
        "The output format should only contain the number, such as 1, 2, 3, and so on.\n\n"
        "The final answer is: "
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. "
        "Please determine which paragraph the abstract is from.\n\n{context}\n\n"
        "The following is an abstract.\n\n{input}\n\n"
        "Please enter the number of the paragraph that the abstract is from. "
        "The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: "
    ),
    "lcc":         ("Please complete the code given below.\n{context}Next line of code:\n"),
    "repobench-p": ("Please complete the code given below.\n{context}{input}Next line of code:\n"),
}

DEFAULT_MAX_SEQ_FULL = 7168
TASK_MAX_SEQ_FULL = {
    "narrativeqa": 5120,
    "gov_report":  6144,
    "qmsum":       6144,
    "multi_news":  6144,
}

DEFAULT_MODEL  = "meta-llama/Llama-3.1-8B"
N_DECODE_STEPS = 5
DEFAULT_N      = 20

# kvpress modes — only imported if needed to avoid bitsandbytes/kvpress conflicts
KVPRESS_MODES = {"snapkv_50", "snapkv_65", "snapkv_35",
                 "snapkv_rot_50", "snapkv_rot_65", "snapkv_rot_35"}


def load_model(model_name: str, mode: str, device: str):
    """Load model and tokenizer for the given mode."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    if mode == "int8":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device,
        )
    elif mode == "nf4":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device,
        )
    elif mode == "fp4":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device,
        )
    else:
        # fp16 for all other modes (kvpress presses work on top of this)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device,
        )

    model.eval()
    return model, tokenizer


def get_press(mode: str):
    """Return a kvpress press instance for the given mode, or None."""
    if mode not in KVPRESS_MODES:
        return None

    try:
        from kl_faith_eval_ystar import _KVPRESS_METHODS
    except ImportError:
        raise SystemExit("kvpress not available in this environment — cannot run kvpress modes")

    _map = {
        "snapkv_50":     "snapkv_press_f50",
        "snapkv_65":     "snapkv_press",
        "snapkv_35":     "snapkv_press_f35",
        "snapkv_rot_50": "snapkv_rerotated_f50",
        "snapkv_rot_65": "snapkv_rerotated",
        "snapkv_rot_35": "snapkv_rerotated_f35",
    }
    key = _map[mode]
    if key not in _KVPRESS_METHODS:
        raise KeyError(f"kvpress method not found: {key}")
    return _KVPRESS_METHODS[key]


def load_task(task: str, data_dir: Path) -> list:
    path = data_dir / f"{task}.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.inference_mode()
def time_one(model, input_ids: torch.Tensor, press, device: str) -> dict | None:
    """
    Measure TTFT and TPT for one example.
    - press=None: plain prefill (fp16 or int8)
    - press=<Press>: kvpress in-place compression included in TTFT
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
        for _ in range(N_DECODE_STEPS):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            step_out = model(input_ids=next_tok, past_key_values=kv, use_cache=True)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts) * 1000)
            next_tok = step_out.logits[0, -1].argmax(keepdim=True).unsqueeze(0)
            kv = step_out.past_key_values
        del kv

        compressed_len = None
        try:
            compressed_len = kv.layers[0].keys.shape[-2]
        except Exception:
            pass

        return {
            "ttft_ms":        ttft_ms,
            "tpt_ms":         sum(step_ms) / len(step_ms),
            "n_tokens":       ids.shape[1],
            "compressed_len": compressed_len,
        }

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",    default=DEFAULT_MODEL)
    p.add_argument("--mode",     required=True,
                   help="fp16 | int8 | snapkv_50 | snapkv_65 | snapkv_35 | "
                        "snapkv_rot_50 | snapkv_rot_65 | snapkv_rot_35")
    p.add_argument("--data_dir", default="lb_data_raw/data")
    p.add_argument("--output",   default="lb_results_base/timing_quant.json")
    p.add_argument("--tasks",    default=",".join(ENGLISH_TASKS))
    p.add_argument("--n",        type=int, default=DEFAULT_N,
                   help="examples per task (default 20, matching main paper timing)")
    p.add_argument("--device",   default="cuda")
    return p.parse_args()


def main():
    args  = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip() in ENGLISH_TASKS]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    print(f"Mode: {args.mode}  |  model: {args.model}  |  n={args.n}/task")
    model, tokenizer = load_model(args.model, args.mode, args.device)
    press = get_press(args.mode)

    mode_results = results.setdefault(args.mode, {})

    for task in tasks:
        dataset      = load_task(task, Path(args.data_dir))
        n_ex         = min(len(dataset), args.n)
        max_seq_full = TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL)
        template     = DATASET2PROMPT[task]

        task_results = mode_results.setdefault(task, {})
        done = sum(1 for i in range(n_ex) if str(i) in task_results)
        print(f"\n[{task}]  n={n_ex}  max_seq={max_seq_full}  done={done}", flush=True)

        for idx in range(n_ex):
            if str(idx) in task_results:
                continue

            ex = dataset[idx]
            prompt = template.format(
                context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
                input=ex.get("input",   "").replace("NEWLINE_CHAR", "\n"),
            )
            full_ids = tokenizer.encode(
                prompt, add_special_tokens=True, return_tensors="pt"
            )
            if full_ids.shape[1] > max_seq_full:
                full_ids = full_ids[:, -max_seq_full:]

            r = time_one(model, full_ids, press, args.device)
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

    # Summary
    print(f"\n=== timing summary: {args.mode} ===")
    print(f"  {'Task':<26}  {'mean ttft_ms':>12}  {'mean tpt_ms':>11}  "
          f"{'mean n_tok':>10}  {'N':>4}")
    print("  " + "-" * 68)
    all_ttft, all_tpt = [], []
    for task in tasks:
        rows = [v for v in mode_results.get(task, {}).values() if v]
        if not rows:
            continue
        mean_ttft = sum(r["ttft_ms"] for r in rows) / len(rows)
        mean_tpt  = sum(r["tpt_ms"]  for r in rows if r.get("tpt_ms")) / max(
            1, sum(1 for r in rows if r.get("tpt_ms"))
        )
        mean_ntok = sum(r["n_tokens"] for r in rows) / len(rows)
        print(f"  {task:<26}  {mean_ttft:>12.0f}  {mean_tpt:>11.1f}  "
              f"{mean_ntok:>10.0f}  {len(rows):>4}")
        all_ttft.append(mean_ttft)
        all_tpt.append(mean_tpt)
    if all_ttft:
        print(f"  {'macro mean':<26}  {sum(all_ttft)/len(all_ttft):>12.0f}  "
              f"{sum(all_tpt)/len(all_tpt):>11.1f}")
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
