"""
wtv_quant_eval.py
-----------------
Measure WTV and F_out faithfulness of a quantized Llama model against the
precomputed full-precision reference stored in ystar_cache_v3.pt.

Cache format (from kl_faith_eval_ystar.py):
  key  : "{task}|{idx}"
  value: {"tokens": int64 (n_gen,), "log_p_full": float16 (n_gen, vocab)}

Usage:
    python wtv_quant_eval.py \\
        --model meta-llama/Llama-3.1-8B \\
        --quant int4 \\
        --cache lb_results_base/ystar_cache_v3.pt \\
        --output lb_results_base/wtv_quant_int4.json

Requires bitsandbytes >= 0.41, transformers >= 4.36, torch >= 2.0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from longbench_eval import qa_f1_score, load_task, DATASET2SCORER

# Constants from kl_faith_eval (inlined to avoid importing PCFG infrastructure)
ENGLISH_TASKS = [
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
    "musique", "gov_report", "qmsum", "multi_news", "trec", "triviaqa",
    "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
]

DEFAULT_MAX_SEQ_FULL = 7168

TASK_MAX_SEQ_FULL = {
    "narrativeqa": 5120,
    "gov_report":  6144,
    "qmsum":       6144,
    "multi_news":  6144,
}

DATASET2MAXLEN = {
    "narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32,
    "2wikimqa": 32, "musique": 32, "gov_report": 512, "qmsum": 512,
    "multi_news": 512, "trec": 64, "triviaqa": 32, "samsum": 128,
    "passage_count": 32, "passage_retrieval_en": 32, "lcc": 64, "repobench-p": 64,
}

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
    "trec":        ("Please determine the type of the question below. "
                    "Here are some examples of questions.\n\n{context}\n{input}"),
    "triviaqa":    ("Answer the question based on the given passage. Only give me the answer and do not output "
                    "any other words. The following are some examples.\n\n{context}\n\n{input}"),
    "samsum":      ("Summarize the dialogue into a few short sentences. "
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


def compute_wtv(log_p_full: torch.Tensor, logits_comp: torch.Tensor) -> float:
    """WTV = E_t[H(P_t) * TV(P_t, Q_t)] / E_t[H(P_t)].

    log_p_full : (S, V) float16/32 — full model log-softmax from cache
    logits_comp: (S, V) float32  — quantized model raw logits
    """
    P = torch.softmax(log_p_full.float(), dim=-1)
    Q = torch.softmax(logits_comp.float(), dim=-1)
    H_P = -(P * log_p_full.float().clamp(min=-100)).sum(-1)  # (S,)
    TV  = 0.5 * (P - Q).abs().sum(-1)                        # (S,)
    den = H_P.mean().item()
    return (H_P * TV).mean().item() / den if den > 1e-9 else 0.0


@torch.inference_mode()
def get_quant_logits(
    model,
    full_ids: torch.Tensor,   # (1, T_prompt)
    ystar_ids: torch.Tensor,  # (S,)
    device: str,
) -> torch.Tensor:
    """Teacher-forced pass: return logits at y* positions, shape (S, V)."""
    ids = torch.cat([full_ids[0], ystar_ids], dim=0).unsqueeze(0).to(device)
    logits = model(input_ids=ids, use_cache=False).logits
    T = full_ids.shape[1]
    return logits[0, T - 1: T - 1 + len(ystar_ids)].cpu()


def run_eval(args):
    cache_path = Path(args.cache)
    print(f"Loading cache: {cache_path}")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    print(f"  {len(cache)} entries loaded")

    gen_cache: dict = {}
    if args.gen_cache:
        gen_cache_path = Path(args.gen_cache)
        if gen_cache_path.exists():
            gen_cache = json.loads(gen_cache_path.read_text())
            print(f"  gen_cache: {len(gen_cache)} full-model generations loaded from {gen_cache_path}")
        else:
            print(f"  WARNING: gen_cache path not found: {gen_cache_path}")

    print(f"Loading {args.model} ({args.quant}) ...")
    if args.quant in ("int4", "fp4"):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4" if args.quant == "fp4" else "nf4",
            bnb_4bit_use_double_quant=args.quant != "fp4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=bnb_cfg, device_map=args.device,
        )
    elif args.quant == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map=args.device,
        )
    else:  # int8
        model = AutoModelForCausalLM.from_pretrained(
            args.model, load_in_8bit=True, device_map=args.device,
        )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip() in ENGLISH_TASKS]

    for task in tasks:
        dataset  = load_task(task, Path(args.data_dir))
        max_seq  = TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL)
        template = DATASET2PROMPT[task]
        task_res = results.setdefault(task, {})
        n        = min(args.n, len(dataset))

        done = sum(1 for i in range(n) if str(i) in task_res)
        print(f"\n[{task}]  n={n}  done={done}", flush=True)

        for idx in range(n):
            if str(idx) in task_res:
                continue

            ex = dataset[idx]
            prompt = template.format(
                context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
                input=ex.get("input", "").replace("NEWLINE_CHAR", "\n"),
            )
            full_ids = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=max_seq,
            ).input_ids

            cache_key = f"{task}|{idx}"
            entry_c = cache.get(cache_key)
            if entry_c is None:
                print(f"  idx={idx}: not in cache, skipping")
                continue

            ystar_ids  = entry_c["tokens"]      # (S,) int64
            log_p_full = entry_c["log_p_full"]  # (S, V) float16

            # WTV
            logits_q = get_quant_logits(model, full_ids, ystar_ids, args.device)
            wtv      = compute_wtv(log_p_full, logits_q)

            # F_out
            gen_ids  = model.generate(
                full_ids.to(args.device),
                max_new_tokens=DATASET2MAXLEN.get(task, args.max_new_tokens),
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_text   = tokenizer.decode(gen_ids[0, full_ids.shape[1]:], skip_special_tokens=True)
            ystar_text = tokenizer.decode(ystar_ids, skip_special_tokens=True)
            full_gen   = gen_cache.get(cache_key, "")
            answers = ex.get("answers") or ([ex["answer"]] if isinstance(ex.get("answer"), str) else ex.get("answer", [""]))
            if not isinstance(answers, list):
                answers = [answers]
            if full_gen:
                fout = qa_f1_score(gen_text, [full_gen])
            else:
                fout = qa_f1_score(gen_text, answers)
            gt = DATASET2SCORER[task](gen_text, answers)

            task_res[str(idx)] = {"wtv": wtv, "fout": fout, "gt": gt,
                                  "gen": gen_text[:200], "ref": ystar_text[:200]}
            out_path.write_text(json.dumps(results))
            print(f"  idx={idx:>3}  wtv={wtv:.4f}  fout={fout:.1f}  gt={gt:.3f}", flush=True)

    print("\n=== Summary ===")
    for task in tasks:
        entries   = [v for v in results.get(task, {}).values() if isinstance(v, dict)]
        wtv_vals  = [e["wtv"]  for e in entries if "wtv"  in e]
        fout_vals = [e["fout"] for e in entries if "fout" in e]
        gt_vals   = [e["gt"]   for e in entries if "gt"   in e]
        if not entries:
            continue
        print(f"  {task:<26}  n={len(entries)}"
              + (f"  WTV={sum(wtv_vals)/len(wtv_vals):.4f}"     if wtv_vals  else "")
              + (f"  F_out={sum(fout_vals)/len(fout_vals):.3f}" if fout_vals else "")
              + (f"  GT={100*sum(gt_vals)/len(gt_vals):.1f}%"   if gt_vals   else ""))

    print(f"\nSaved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",          default="meta-llama/Llama-3.1-8B")
    p.add_argument("--quant",          default="int4", choices=["int4", "fp4", "int8", "fp16"])
    p.add_argument("--cache",          default="lb_results_base/ystar_cache_v3.pt")
    p.add_argument("--output",         default="lb_results_base/wtv_quant_int4.json")
    p.add_argument("--data_dir",       default="lb_data_raw/data")
    p.add_argument("--tasks",          default=",".join(ENGLISH_TASKS))
    p.add_argument("--n",              type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--device",         default="cuda")
    p.add_argument("--gen_cache",      default="lb_results_base/gen_cache_full.json",
                   help="JSON of full-model generated text {task|idx: text}; if set, F_out uses this as reference")
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
