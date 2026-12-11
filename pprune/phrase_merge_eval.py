"""
phrase_merge_eval.py
--------------------
Pilot evaluation of token-merge phrase compression.

Instead of deleting low-scoring phrase chunks (as in phr128/phr160), each
unselected chunk is replaced by a single virtual token.

Two variants:

  merge_mean    -- inputs_embeds[virtual] = mean(e_i): raw mean of token embeddings.

  merge_prenorm -- inputs_embeds[virtual] = mean(e_i) for the residual stream, BUT
                   a forward hook on model.model.layers[0].input_layernorm replaces
                   that layer's OUTPUT at virtual positions with mean(LN(e_i)) —
                   the mean of per-token individually-normalised embeddings.
                   W_Q/W_K/W_V at layer 0 therefore see mean(LN(e_i)) exactly,
                   without double normalisation.  Subsequent layers compute normally
                   on whatever layer 0 produces.  The hook is bounds-checked so it
                   is a no-op during decode steps (single-token input).

Selection logic (chunk_size, tail_frac, word scoring) mirrors phr128_t20 so the
deletion baseline is a direct apples-to-apples comparison.

Metrics collected per example per method:
  KL    -- mean KL(P_full || P_comp) over y* steps (teacher-forced)
  WTV   -- entropy-weighted TV over y* steps
  F_out -- word-level F1 between compressed generation and y*
  GT    -- LongBench ground-truth accuracy of compressed generation

Output: checkpoint dict with keys task|method|idx (KL), WTV|..., Fout|..., GT|...
Uses the existing ystar cache (--ystar_cache) so y*/P_full are not recomputed.

Usage:
    python phrase_merge_eval.py \\
        --model meta-llama/Llama-3.1-8B \\
        --data_dir lb_data_raw/data \\
        --ystar_cache lb_results_base/ystar_cache_v3.pt \\
        --output lb_results_base/phrase_merge_pilot.json \\
        --tasks narrativeqa,hotpotqa,gov_report \\
        --methods merge_prenorm,merge_mean,chunk_word128_t20 \\
        --fraction 0.35 \\
        --n 20
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from kl_faith_eval import (
    ENGLISH_TASKS,
    DATASET2PROMPT,
    DATASET2MAXLEN,
    DEFAULT_MAX_SEQ_COMP,
    DEFAULT_MAX_SEQ_FULL,
    TASK_MAX_SEQ_COMP,
    TASK_MAX_SEQ_FULL,
    CHUNK_CONFIGS,
    chunk_truncate,
    load_ckpt,
    save_ckpt,
    fmt_duration,
    fmt_eta,
    YSTAR_STOP_TOKENS,
    _chunk_scores_word,
)
from kl_faith_eval_ystar import (
    get_comp_log_probs,
    load_ystar_cache,
    get_from_cache,
    kl_divergence,
    wtv_components,
)
from compress_train import load_compressor
from longbench_eval import (
    qa_f1_score,
    DATASET2SCORER,
)

# ---------------------------------------------------------------------------
# Merge method configs
# ---------------------------------------------------------------------------

MERGE_CONFIGS = {
    "merge_mean":        dict(chunk_size=128, tail_frac=0.20, head_frac=0.10, use_prenorm=False),
    "merge_prenorm":     dict(chunk_size=128, tail_frac=0.20, head_frac=0.10, use_prenorm=True),
    "merge_prenorm_c64": dict(chunk_size=64,  tail_frac=0.20, head_frac=0.10, use_prenorm=True),
}

NEAREST_CONFIGS = {
    "merge_nearest":     dict(chunk_size=128, tail_frac=0.20, head_frac=0.10),
    "merge_nearest_c64": dict(chunk_size=64,  tail_frac=0.20, head_frac=0.10),
    "merge_nearest_c32": dict(chunk_size=32,  tail_frac=0.20, head_frac=0.10),
}

# Local deletion configs (chunk_truncate kwargs) not present in kl_faith_eval.CHUNK_CONFIGS
LOCAL_CHUNK_CONFIGS = {
    "deletion_c64": dict(chunk_size=64, tail_frac=0.20, head_frac=0.10),
    "deletion_c32": dict(chunk_size=32, tail_frac=0.20, head_frac=0.10),
}

# ---------------------------------------------------------------------------
# Hook: inject mean(LN(e_i)) at virtual token positions in layer-0 LN output
# ---------------------------------------------------------------------------

@contextmanager
def prenorm_injection_hook(model, virtual_positions: list, prenormed_embeds: list):
    """Replace layer-0 input_layernorm output at virtual positions with
    pre-computed mean(LN(e_i)), so W_Q/W_K/W_V see the correct value.

    Bounds-checked: during decode steps the output has seq_len=1, so positions
    outside [0, seq_len) are silently skipped (hook becomes a no-op).

    virtual_positions : list of int — indices in the new compressed sequence
    prenormed_embeds  : list of (d_model,) tensors, one per virtual position
    """
    if not virtual_positions:
        yield
        return

    def hook_fn(module, input, output):
        seq_len = output.shape[1]
        for pos, embed in zip(virtual_positions, prenormed_embeds):
            if pos < seq_len:
                output[:, pos, :] = embed.to(dtype=output.dtype, device=output.device)
        return output

    handle = model.model.layers[0].input_layernorm.register_forward_hook(hook_fn)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def _nullctx():
    yield


# ---------------------------------------------------------------------------
# Core: build merged inputs_embeds
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_merge_embeds(
    model,
    full_ids: torch.Tensor,
    question_ids: Optional[torch.Tensor],
    tokenizer,
    fraction: float = 0.65,
    chunk_size: int = 128,
    tail_frac: float = 0.20,
    head_frac: float = 0.10,
    use_prenorm: bool = True,
    device: str = "cuda",
) -> tuple:
    """Build inputs_embeds for the merged compressed prompt.

    Returns (inputs_embeds, virtual_positions, prenormed_embeds):
      inputs_embeds    : (1, new_T, d_model) — virtual positions hold mean(e_i)
      virtual_positions: list[int] — position indices of virtual tokens in new_T
      prenormed_embeds : list[Tensor(d_model)] — mean(LN(e_i)) per virtual token,
                         or [] when use_prenorm=False

    new_T = kept_tokens + n_virtual_tokens   (n_virtual = number of dropped chunks)
    """
    embed_tokens = model.model.embed_tokens
    ln0 = model.model.layers[0].input_layernorm

    T = full_ids.shape[1]
    budget  = max(1, int(T * fraction))
    tail_n  = min(T, max(0, int(budget * tail_frac)))
    head_n  = min(T - tail_n, max(0, int(budget * head_frac)))
    head_budget = budget - tail_n - head_n

    middle_start = head_n
    middle_end   = T - tail_n

    starts     = list(range(middle_start, middle_end, chunk_size))
    chunks_ids = [full_ids[:, s:min(s + chunk_size, middle_end)] for s in starts]

    has_q = question_ids is not None and question_ids.shape[1] > 0
    scores = (_chunk_scores_word(chunks_ids, question_ids, tokenizer)
              if has_q and chunks_ids else [0] * len(chunks_ids))

    # Greedy whole-chunk selection (no partial chunks for simplicity)
    order = sorted(range(len(chunks_ids)), key=lambda i: (-scores[i], -i))
    selected_set: set[int] = set()
    remaining = head_budget
    for ci in order:
        clen = chunks_ids[ci].shape[1]
        if clen <= remaining:
            selected_set.add(ci)
            remaining -= clen

    parts: list[torch.Tensor] = []
    virtual_positions: list[int] = []
    prenormed_embeds: list[torch.Tensor] = []
    pos = 0

    if head_n > 0:
        parts.append(embed_tokens(full_ids[:, :head_n].to(device)))
        pos += head_n

    for ci in range(len(chunks_ids)):
        cids = chunks_ids[ci]
        if ci in selected_set:
            parts.append(embed_tokens(cids.to(device)))
            pos += cids.shape[1]
        else:
            e_raw = embed_tokens(cids[0].to(device))   # (k, d)
            raw_mean = e_raw.mean(dim=0)                # (d,)
            parts.append(raw_mean.unsqueeze(0).unsqueeze(0))  # (1, 1, d)
            virtual_positions.append(pos)
            if use_prenorm:
                prenormed_embeds.append(ln0(e_raw).mean(dim=0).detach())
            pos += 1

    if tail_n > 0:
        parts.append(embed_tokens(full_ids[:, T - tail_n:].to(device)))

    inputs_embeds = (torch.cat(parts, dim=1) if parts
                     else embed_tokens(full_ids.to(device)))

    return inputs_embeds, virtual_positions, prenormed_embeds


# ---------------------------------------------------------------------------
# Nearest-vocabulary-token compression
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_nearest_ids(
    model,
    full_ids: torch.Tensor,
    question_ids: Optional[torch.Tensor],
    tokenizer,
    fraction: float = 0.65,
    chunk_size: int = 128,
    tail_frac: float = 0.20,
    head_frac: float = 0.10,
    device: str = "cuda",
    vocab_norm: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, list[int], list[int]]:
    """Replace each unselected chunk with its nearest-vocabulary token by cosine sim.

    Returns (comp_ids, nearest_ids_list, collision_positions):
      comp_ids         : (1, new_T) int64 — fully real token IDs, standard input_ids path
      nearest_ids_list : list[int] — the vocab token chosen per unselected chunk (for logging)
      collision_map    : dict mapping nearest_id -> count (to diagnose repeated tokens)

    vocab_norm: pre-normalised (V, d) float tensor; computed once and passed in for efficiency.
    """
    embed_tokens = model.model.embed_tokens
    if vocab_norm is None:
        vocab_norm = F.normalize(embed_tokens.weight.float(), dim=1)  # (V, d)

    T = full_ids.shape[1]
    budget      = max(1, int(T * fraction))
    tail_n      = min(T, max(0, int(budget * tail_frac)))
    head_n      = min(T - tail_n, max(0, int(budget * head_frac)))
    head_budget = budget - tail_n - head_n

    middle_start = head_n
    middle_end   = T - tail_n

    starts     = list(range(middle_start, middle_end, chunk_size))
    chunks_ids = [full_ids[:, s:min(s + chunk_size, middle_end)] for s in starts]

    has_q = question_ids is not None and question_ids.shape[1] > 0
    scores = (_chunk_scores_word(chunks_ids, question_ids, tokenizer)
              if has_q and chunks_ids else [0] * len(chunks_ids))

    order = sorted(range(len(chunks_ids)), key=lambda i: (-scores[i], -i))
    selected_set: set[int] = set()
    remaining = head_budget
    for ci in order:
        clen = chunks_ids[ci].shape[1]
        if clen <= remaining:
            selected_set.add(ci)
            remaining -= clen

    parts: list[torch.Tensor] = []
    nearest_ids_list: list[int] = []
    from collections import Counter
    collision_map: Counter = Counter()

    if head_n > 0:
        parts.append(full_ids[:, :head_n])

    for ci in range(len(chunks_ids)):
        cids = chunks_ids[ci]
        if ci in selected_set:
            parts.append(cids)
        else:
            e_raw   = embed_tokens(cids[0].to(device)).float()  # (k, d)
            mean_e  = F.normalize(e_raw.mean(dim=0), dim=0)     # (d,)
            # cosine similarity against entire vocabulary
            sims    = vocab_norm.to(device) @ mean_e            # (V,)
            nn_id   = int(sims.argmax().item())
            nearest_ids_list.append(nn_id)
            collision_map[nn_id] += 1
            parts.append(torch.tensor([[nn_id]], dtype=full_ids.dtype))

    if tail_n > 0:
        parts.append(full_ids[:, T - tail_n:])

    comp_ids = (torch.cat(parts, dim=1) if parts else full_ids)
    return comp_ids, nearest_ids_list, dict(collision_map)


# ---------------------------------------------------------------------------
# Chunk-specific partial forward pass
# ---------------------------------------------------------------------------

class _EarlyExit(Exception):
    pass


@torch.inference_mode()
def compute_chunk_summary(model, chunk_ids: torch.Tensor, n_layers: int,
                           device: str) -> torch.Tensor:
    """Run chunk through the first n_layers of the model; return last-token hidden state.

    Uses an exception-based early exit so the full model setup (RoPE, causal mask)
    runs correctly without executing all 32 layers.
    Returns (d_model,) float16 tensor.
    """
    captured: dict = {}

    def hook_fn(module, input, output):
        # output may be a tuple (hidden_states, ...) or a plain tensor
        hidden = output[0] if isinstance(output, tuple) else output
        captured["hidden"] = hidden[0, -1, :].detach()
        raise _EarlyExit

    handle = model.model.layers[n_layers - 1].register_forward_hook(hook_fn)
    try:
        model.model(input_ids=chunk_ids.to(device), use_cache=False)
    except _EarlyExit:
        pass
    finally:
        handle.remove()

    return captured["hidden"]


@contextmanager
def midlayer_injection_hook(model, virtual_positions: list,
                             chunk_summaries: list, inject_layer: int):
    """Pre-hook on layer `inject_layer`: replaces virtual-position hidden states
    with pre-computed chunk summaries before that layer processes them.

    Bounds-checked: a no-op during decode steps (seq_len == 1).
    """
    if not virtual_positions:
        yield
        return

    def pre_hook_fn(module, args):
        hidden = args[0]  # (batch, seq, d)
        if hidden.shape[1] == 1:
            return  # decode step — skip
        modified = hidden.clone()
        for pos, summary in zip(virtual_positions, chunk_summaries):
            if pos < modified.shape[1]:
                modified[:, pos, :] = summary.to(dtype=modified.dtype,
                                                  device=modified.device)
        return (modified,) + args[1:]

    handle = model.model.layers[inject_layer].register_forward_pre_hook(pre_hook_fn)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def build_forward_pass_embeds(
    model,
    full_ids: torch.Tensor,
    question_ids: Optional[torch.Tensor],
    tokenizer,
    fraction: float = 0.65,
    chunk_size: int = 128,
    tail_frac: float = 0.20,
    head_frac: float = 0.10,
    n_layers: int = 8,
    device: str = "cuda",
) -> tuple:
    """Build inputs_embeds + chunk summaries for meet-in-middle injection.

    Returns (inputs_embeds, virtual_positions, chunk_summaries):
      inputs_embeds    : (1, new_T, d_model) — virtual positions hold mean(e_i) placeholder
      virtual_positions: list[int]
      chunk_summaries  : list[Tensor(d_model)] — last-token hidden state at layer n_layers-1

    The placeholder values at virtual positions flow through layers 0..n_layers-1 and
    are replaced before layer n_layers by midlayer_injection_hook, so the placeholder
    choice only affects cross-token attention in those early layers.
    """
    embed_tokens = model.model.embed_tokens

    T = full_ids.shape[1]
    budget      = max(1, int(T * fraction))
    tail_n      = min(T, max(0, int(budget * tail_frac)))
    head_n      = min(T - tail_n, max(0, int(budget * head_frac)))
    head_budget = budget - tail_n - head_n

    middle_start = head_n
    middle_end   = T - tail_n

    starts     = list(range(middle_start, middle_end, chunk_size))
    chunks_ids = [full_ids[:, s:min(s + chunk_size, middle_end)] for s in starts]

    has_q = question_ids is not None and question_ids.shape[1] > 0
    scores = (_chunk_scores_word(chunks_ids, question_ids, tokenizer)
              if has_q and chunks_ids else [0] * len(chunks_ids))

    order = sorted(range(len(chunks_ids)), key=lambda i: (-scores[i], -i))
    selected_set: set[int] = set()
    remaining = head_budget
    for ci in order:
        clen = chunks_ids[ci].shape[1]
        if clen <= remaining:
            selected_set.add(ci)
            remaining -= clen

    parts: list[torch.Tensor] = []
    virtual_positions: list[int] = []
    chunk_summaries: list[torch.Tensor] = []
    pos = 0

    if head_n > 0:
        parts.append(embed_tokens(full_ids[:, :head_n].to(device)))
        pos += head_n

    for ci in range(len(chunks_ids)):
        cids = chunks_ids[ci]
        if ci in selected_set:
            parts.append(embed_tokens(cids.to(device)))
            pos += cids.shape[1]
        else:
            # Placeholder: raw mean embedding (gets replaced by hook at layer n_layers)
            e_raw = embed_tokens(cids[0].to(device))
            parts.append(e_raw.mean(dim=0).unsqueeze(0).unsqueeze(0))
            virtual_positions.append(pos)
            # Chunk summary: last-token hidden state after n_layers
            summary = compute_chunk_summary(model, cids, n_layers, device)
            chunk_summaries.append(summary)
            pos += 1

    if tail_n > 0:
        parts.append(embed_tokens(full_ids[:, T - tail_n:].to(device)))

    inputs_embeds = (torch.cat(parts, dim=1) if parts
                     else embed_tokens(full_ids.to(device)))

    return inputs_embeds, virtual_positions, chunk_summaries


FORWARD_PASS_CONFIGS = {
    "merge_fp4":     dict(chunk_size=128, tail_frac=0.20, head_frac=0.10, n_layers=4),
    "merge_fp8":     dict(chunk_size=128, tail_frac=0.20, head_frac=0.10, n_layers=8),
    "merge_fp4_c64": dict(chunk_size=64,  tail_frac=0.20, head_frac=0.10, n_layers=4),
    "merge_fp4_c32": dict(chunk_size=32,  tail_frac=0.20, head_frac=0.10, n_layers=4),
}


# ---------------------------------------------------------------------------
# Teacher-force path using inputs_embeds
# ---------------------------------------------------------------------------

@torch.inference_mode()
def get_comp_log_probs_embeds(
    model,
    comp_embeds: torch.Tensor,
    ystar: torch.Tensor,
    device: str,
    hook_factory=None,
) -> Optional[torch.Tensor]:
    """Teacher-force the model on [comp_embeds + ystar] using inputs_embeds.

    hook_factory: callable returning a context manager that installs any injection
                  hook (prenorm or midlayer); None means no hook.
    Returns log_p_comp (n_gen, vocab) float32 on CPU, or None on OOM.
    """
    n_gen = ystar.shape[0]
    n_prompt_comp = comp_embeds.shape[1]

    ystar_embeds = model.model.embed_tokens(
        ystar.unsqueeze(0).to(device)
    ).to(comp_embeds.dtype)

    full_embeds = torch.cat([comp_embeds, ystar_embeds], dim=1)
    attn_mask   = torch.ones(1, full_embeds.shape[1], dtype=torch.long, device=device)

    ctx = hook_factory() if hook_factory else _nullctx()

    try:
        with ctx:
            out = model(inputs_embeds=full_embeds, attention_mask=attn_mask)
        comp_logits = out.logits[0, n_prompt_comp - 1 : -1, :].float()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None

    if comp_logits.shape[0] != n_gen:
        return None

    return F.log_softmax(comp_logits, dim=-1).cpu()


# ---------------------------------------------------------------------------
# Generation paths (for F_out and GT)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_from_embeds(
    model,
    comp_embeds: torch.Tensor,
    max_new_tokens: int,
    device: str,
    hook_factory=None,
) -> Optional[torch.Tensor]:
    """Generate from compressed prompt given as inputs_embeds.

    hook_factory: callable returning a context manager; None means no hook.
    Returns generated token IDs (n_gen,) int64 on CPU, or None on OOM.
    When inputs_embeds is used, model.generate() returns sequences that do NOT
    include the prompt tokens (no input_ids to prepend), so the full output is
    the generated portion.
    """
    attn_mask = torch.ones(1, comp_embeds.shape[1], dtype=torch.long, device=device)
    eos_id = model.config.eos_token_id
    eos_id = [eos_id] if isinstance(eos_id, int) else (eos_id or [])

    ctx = hook_factory() if hook_factory else _nullctx()

    try:
        with ctx:
            out = model.generate(
                inputs_embeds=comp_embeds,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_id or None,
            )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None

    # With inputs_embeds, generate() returns a plain tensor of only generated tokens
    gen = out[0]
    return gen.cpu() if gen.numel() > 0 else None


@torch.inference_mode()
def generate_from_ids(
    model,
    comp_ids: torch.Tensor,
    max_new_tokens: int,
    device: str,
) -> Optional[torch.Tensor]:
    """Generate from compressed prompt given as input_ids.

    Returns generated token IDs (n_gen,) int64 on CPU, or None on OOM.
    """
    comp_ids  = comp_ids.to(device)
    n_prompt  = comp_ids.shape[1]
    attn_mask = torch.ones_like(comp_ids)
    eos_id    = model.config.eos_token_id
    eos_id    = [eos_id] if isinstance(eos_id, int) else (eos_id or [])

    try:
        out = model.generate(
            input_ids=comp_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id or None,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None

    gen = out[0, n_prompt:]
    return gen.cpu() if gen.numel() > 0 else None


# ---------------------------------------------------------------------------
# Eval loop
# ---------------------------------------------------------------------------

def run_merge_eval(
    model,
    tokenizer,
    tasks: list,
    methods: list,
    data_dir: Path,
    output_path: Path,
    max_examples: int,
    device: str,
    ystar_cache: dict,
    start_idx: int = 0,
    holdout_stride: int = 0,
    is_holdout: bool = False,
    fraction: float = 0.65,
    budget: Optional[int] = None,
    trained_compressor=None,
    eval_max_seq: Optional[int] = None,
    do_wtv: bool = True,
    do_fout: bool = True,
    do_gt: bool = True,
):
    # Pre-normalise vocabulary embeddings once for nearest-neighbour lookup
    vocab_norm: Optional[torch.Tensor] = None
    if any(m in NEAREST_CONFIGS for m in methods):
        vocab_norm = F.normalize(
            model.model.embed_tokens.weight.float(), dim=1
        ).to(device)
    ckpt = load_ckpt(output_path)

    n_tasks    = len(tasks)
    n_methods  = len(methods)
    total_work = n_tasks * max_examples * n_methods
    completed_at_start = sum(
        1 for k, v in ckpt.items()
        if isinstance(v, (float, type(None)))
        and not k.startswith(("WTV|", "TV|", "WTV_num|", "WTV_den|", "TV_sum|",
                              "Fout|", "GT|"))
    )

    print(f"\n{'='*72}")
    print(f"Phrase merge eval (fraction={fraction:.0%})")
    print(f"  Tasks  : {n_tasks}  ({', '.join(tasks[:4])}{'...' if n_tasks > 4 else ''})")
    print(f"  Methods: {', '.join(methods)}")
    print(f"  Metrics: KL" +
          (" WTV" if do_wtv else "") +
          (" F_out" if do_fout else "") +
          (" GT" if do_gt else ""))
    print(f"  N/task : {max_examples}")
    print(f"  Total  : {total_work} scores  ({completed_at_start} already done)")
    print(f"{'='*72}\n")

    grand_done  = completed_at_start
    grand_start = time.time()

    for t_idx, task in enumerate(tasks):
        data_file = data_dir / f"{task}.jsonl"
        if not data_file.exists():
            print(f"[{task}] SKIP — no data file")
            continue

        with open(data_file) as f:
            dataset = [json.loads(line) for line in f if line.strip()]

        template     = DATASET2PROMPT.get(task, "{context}{input}")
        max_new      = DATASET2MAXLEN.get(task, 64)
        max_seq_comp = TASK_MAX_SEQ_COMP.get(task, DEFAULT_MAX_SEQ_COMP)
        max_seq_full = TASK_MAX_SEQ_FULL.get(task, DEFAULT_MAX_SEQ_FULL)
        scorer_fn    = DATASET2SCORER.get(task, qa_f1_score)
        end_idx      = min(start_idx + max_examples, len(dataset))
        n_ex         = end_idx - start_idx

        task_start = time.time()
        print(f"[{task}  {t_idx+1}/{n_tasks}]")

        for idx in range(start_idx, end_idx):
            if holdout_stride > 0:
                is_holdout_ex = (idx % holdout_stride == 0)
                if is_holdout and not is_holdout_ex:
                    continue
                if not is_holdout and is_holdout_ex:
                    continue

            ex = dataset[idx]
            question_text = ex.get("input", "").replace("NEWLINE_CHAR", "\n")
            prompt = template.format(
                context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
                input=question_text,
            )
            answers = ex.get("answers", ex.get("answer", []))
            if isinstance(answers, str):
                answers = [answers]

            full_ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt")
            full_ids_for_comp = (full_ids[:, -max_seq_full:]
                                 if full_ids.shape[1] > max_seq_full else full_ids)

            # Hard cap for consistent eval (e.g. match training max_seq)
            if eval_max_seq is not None and full_ids_for_comp.shape[1] > eval_max_seq:
                full_ids_for_comp = full_ids_for_comp[:, -eval_max_seq:]

            # Per-example fraction when a fixed token budget is requested
            ex_fraction = (min(budget / full_ids_for_comp.shape[1], 1.0)
                           if budget is not None else fraction)

            ystar, log_p_full = get_from_cache(ystar_cache, task, idx)
            if ystar is None:
                print(f"  [SKIP: no y* cache for {task}|{idx}]", flush=True)
                grand_done += n_methods
                continue

            # Recompute log_p_full when: (a) tokens-only cache (log_p_full is None),
            # or (b) eval_max_seq truncated the prompt (reference must match input).
            original_len = min(full_ids.shape[1], max_seq_full)
            needs_recompute = (log_p_full is None) or (
                eval_max_seq is not None and full_ids_for_comp.shape[1] < original_len
            )
            if needs_recompute:
                log_p_full = get_comp_log_probs(
                    model, full_ids_for_comp, ystar.to(device), None, device)

            # Decode y* once for F_out comparisons
            ystar_text = tokenizer.decode(ystar, skip_special_tokens=True)
            n_gen = ystar.shape[0]

            for method in methods:
                ck_key = f"{task}|{method}|{idx}"
                all_done = (ck_key in ckpt and
                            (not do_wtv  or f"WTV|{ck_key}"  in ckpt) and
                            (not do_fout or f"Fout|{ck_key}" in ckpt) and
                            (not do_gt   or f"GT|{ck_key}"   in ckpt))
                if all_done:
                    grand_done += 1
                    continue

                # Build compressed representation
                comp_embeds = comp_ids = None
                hook_factory = None

                if method in MERGE_CONFIGS:
                    cfg = MERGE_CONFIGS[method]
                    q_ids = (tokenizer.encode(question_text, add_special_tokens=False,
                                              return_tensors="pt")
                             if question_text else None)
                    comp_embeds, virt_pos, prenormed = build_merge_embeds(
                        model, full_ids_for_comp, q_ids, tokenizer,
                        fraction=ex_fraction, device=device, **cfg,
                    )
                    if virt_pos and prenormed:
                        _vp, _pe = virt_pos, prenormed
                        hook_factory = lambda _vp=_vp, _pe=_pe: prenorm_injection_hook(
                            model, _vp, _pe)
                elif method in NEAREST_CONFIGS:
                    cfg = NEAREST_CONFIGS[method]
                    q_ids = (tokenizer.encode(question_text, add_special_tokens=False,
                                              return_tensors="pt")
                             if question_text else None)
                    comp_ids, _nn_ids, _collisions = build_nearest_ids(
                        model, full_ids_for_comp, q_ids, tokenizer,
                        fraction=ex_fraction, device=device,
                        vocab_norm=vocab_norm, **cfg,
                    )
                    if comp_ids.shape[1] > max_seq_comp:
                        comp_ids = comp_ids[:, -max_seq_comp:]
                elif method in FORWARD_PASS_CONFIGS:
                    cfg = FORWARD_PASS_CONFIGS[method]
                    q_ids = (tokenizer.encode(question_text, add_special_tokens=False,
                                              return_tensors="pt")
                             if question_text else None)
                    comp_embeds, virt_pos, chunk_sums = build_forward_pass_embeds(
                        model, full_ids_for_comp, q_ids, tokenizer,
                        fraction=ex_fraction, device=device, **cfg,
                    )
                    if virt_pos:
                        _vp, _cs, _nl = virt_pos, chunk_sums, cfg["n_layers"]
                        hook_factory = lambda _vp=_vp, _cs=_cs, _nl=_nl: midlayer_injection_hook(
                            model, _vp, _cs, inject_layer=_nl)
                elif method in CHUNK_CONFIGS:
                    q_ids = (tokenizer.encode(question_text, add_special_tokens=False,
                                              return_tensors="pt")
                             if question_text else None)
                    cfg = dict(CHUNK_CONFIGS[method])
                    cfg["fraction"] = ex_fraction
                    comp_ids = chunk_truncate(full_ids_for_comp, q_ids,
                                              tokenizer=tokenizer, **cfg)
                    if comp_ids.shape[1] > max_seq_comp:
                        comp_ids = comp_ids[:, -max_seq_comp:]
                elif method in LOCAL_CHUNK_CONFIGS:
                    q_ids = (tokenizer.encode(question_text, add_special_tokens=False,
                                              return_tensors="pt")
                             if question_text else None)
                    cfg = dict(LOCAL_CHUNK_CONFIGS[method])
                    cfg["fraction"] = ex_fraction
                    comp_ids = chunk_truncate(full_ids_for_comp, q_ids,
                                              tokenizer=tokenizer, **cfg)
                    if comp_ids.shape[1] > max_seq_comp:
                        comp_ids = comp_ids[:, -max_seq_comp:]
                elif method == "trained_compressor" and trained_compressor is not None:
                    tc_max_seq = trained_compressor.in_pos_emb.num_embeddings
                    tc_ids = full_ids_for_comp[:, -tc_max_seq:] if full_ids_for_comp.shape[1] > tc_max_seq else full_ids_for_comp
                    with torch.no_grad():
                        input_embeds = model.model.embed_tokens(tc_ids.to(device))
                    budget_tc = max(1, int(tc_ids.shape[1] * ex_fraction))
                    with torch.no_grad():
                        comp_embeds = trained_compressor(
                            input_embeds.float(), budget_tc
                        ).half()
                else:
                    print(f"  [SKIP: unknown method {method}]")
                    grand_done += 1
                    continue

                # --- KL / WTV (teacher-forced) ---
                kl = wtv = None
                if ck_key not in ckpt or (do_wtv and f"WTV|{ck_key}" not in ckpt):
                    if comp_embeds is not None:
                        log_p_comp = get_comp_log_probs_embeds(
                            model, comp_embeds, ystar, device,
                            hook_factory=hook_factory)
                    else:
                        log_p_comp = get_comp_log_probs(
                            model, comp_ids, ystar, None, device)

                    if log_p_comp is not None:
                        kl = kl_divergence(log_p_full, log_p_comp)
                        ckpt[ck_key] = kl
                        if do_wtv:
                            wc  = wtv_components(log_p_full, log_p_comp)
                            wtv = wc["wtv"]
                            ckpt[f"WTV|{ck_key}"]     = wtv
                            ckpt[f"WTV_num|{ck_key}"] = wc["wtv_num"]
                            ckpt[f"WTV_den|{ck_key}"] = wc["wtv_den"]
                            ckpt[f"TV_sum|{ck_key}"]  = wc["tv_sum"]
                    else:
                        ckpt[ck_key] = None

                # --- F_out / GT (generation) ---
                fout = gt = None
                need_gen = ((do_fout and f"Fout|{ck_key}" not in ckpt) or
                            (do_gt   and f"GT|{ck_key}"   not in ckpt))
                if need_gen:
                    if comp_embeds is not None:
                        gen_tokens = generate_from_embeds(
                            model, comp_embeds, max_new, device,
                            hook_factory=hook_factory)
                    else:
                        gen_tokens = generate_from_ids(model, comp_ids, max_new, device)

                    if gen_tokens is not None and gen_tokens.numel() > 0:
                        pred_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                        if do_fout and f"Fout|{ck_key}" not in ckpt:
                            fout = qa_f1_score(pred_text, [ystar_text])
                            ckpt[f"Fout|{ck_key}"] = fout
                        if do_gt and f"GT|{ck_key}" not in ckpt:
                            gt = scorer_fn(pred_text, answers)
                            ckpt[f"GT|{ck_key}"] = gt
                    else:
                        if do_fout:
                            ckpt[f"Fout|{ck_key}"] = None
                        if do_gt:
                            ckpt[f"GT|{ck_key}"] = None

                save_ckpt(ckpt, output_path)
                grand_done += 1

                elapsed   = time.time() - grand_start
                grand_eta = fmt_eta(grand_done - completed_at_start,
                                    total_work - completed_at_start, elapsed)
                kl_s   = f"{kl:.4f}"   if kl   is not None else (f"{ckpt.get(ck_key, '?')}" if isinstance(ckpt.get(ck_key), float) else " OOM")
                wtv_s  = f"  WTV={wtv:.4f}"   if wtv  is not None else ""
                fout_s = f"  Fo={fout:.3f}"   if fout is not None else ""
                gt_s   = f"  GT={gt:.1f}"     if gt   is not None else ""
                print(
                    f"  ex {idx+1:>4}/{n_ex}  {method:<22}"
                    f"  KL={kl_s}{wtv_s}{fout_s}{gt_s}"
                    f"  [{grand_eta} total]",
                    flush=True,
                )

        # Per-task summary
        print(f"\n  --- {task} summary ---")
        for m in methods:
            def _mean(prefix):
                key = f"{prefix}{task}|{m}|" if prefix else f"{task}|{m}|"
                vals = [ckpt[f"{key}{i}"] for i in range(n_ex)
                        if isinstance(ckpt.get(f"{key}{i}"), float)]
                return np.mean(vals) if vals else float("nan"), len(vals)

            kl_m,   nkl  = _mean("")
            wtv_m,  _    = _mean("WTV|")
            fout_m, _    = _mean("Fout|")
            gt_m,   _    = _mean("GT|")
            print(f"  {m:<24}  n={nkl}  KL={kl_m:.4f}"
                  + (f"  WTV={wtv_m:.4f}"  if do_wtv  else "")
                  + (f"  F_out={fout_m:.1f}" if do_fout else "")
                  + (f"  GT={gt_m:.1f}"    if do_gt   else ""))
        print(f"  [{fmt_duration(time.time() - task_start)}]\n")

    # Grand summary
    print(f"\n{'='*72}")
    print("SUMMARY")
    print(f"{'='*72}")
    hdr = f"  {'method':<24}  {'n':>4}  {'KL':>8}"
    if do_wtv:  hdr += f"  {'WTV':>8}"
    if do_fout: hdr += f"  {'F_out':>7}"
    if do_gt:   hdr += f"  {'GT':>7}"
    print(hdr)
    for m in methods:
        def _all(prefix):
            key = f"{prefix}{{}}" if prefix else "{}"
            vals = [ckpt[key.format(f"{t}|{m}|{i}")]
                    for t in tasks for i in range(max_examples)
                    if isinstance(ckpt.get(key.format(f"{t}|{m}|{i}")), float)]
            return np.mean(vals) if vals else float("nan"), len(vals)
        kl_m,   n    = _all("")
        wtv_m,  _    = _all("WTV|")
        fout_m, _    = _all("Fout|")
        gt_m,   _    = _all("GT|")
        row = f"  {m:<24}  {n:>4}  {kl_m:>8.4f}"
        if do_wtv:  row += f"  {wtv_m:>8.4f}"
        if do_fout: row += f"  {fout_m:>7.1f}"
        if do_gt:   row += f"  {gt_m:>7.1f}"
        print(row)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",       default="meta-llama/Llama-3.1-8B")
    p.add_argument("--data_dir",    default="lb_data_raw/data")
    p.add_argument("--ystar_cache", default="lb_results_base/ystar_cache_v3.pt")
    p.add_argument("--output",      default="lb_results_base/phrase_merge_pilot.json")
    p.add_argument("--tasks",       default=",".join(ENGLISH_TASKS[:6]))
    p.add_argument("--methods",     default="merge_prenorm,merge_mean,chunk_word128_t20")
    p.add_argument("--fraction",    type=float, default=0.65)
    p.add_argument("--budget",      type=int,   default=None,
                   help="Fixed token budget (overrides --fraction; fraction computed per-example)")
    p.add_argument("--n",           type=int,   default=20)
    p.add_argument("--start_idx",      type=int,   default=0,
                   help="First example index to evaluate")
    p.add_argument("--holdout_stride", type=int,   default=0,
                   help="Evaluate only idx %% stride == 0 (holdout=True) or skip those (holdout=False)")
    p.add_argument("--is_holdout",     action="store_true",
                   help="When set with --holdout_stride, evaluate only the held-out examples")
    p.add_argument("--no_wtv",         action="store_true")
    p.add_argument("--no_fout",        action="store_true")
    p.add_argument("--no_gt",          action="store_true")
    p.add_argument("--compressor_path", default=None,
                   help="Path to trained compressor checkpoint for 'trained_compressor' method")
    p.add_argument("--eval_max_seq",   type=int, default=None,
                   help="Cap all prompts to this length and recompute log_p_full from capped prompt")
    return p.parse_args()


def main():
    args    = parse_args()
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    tasks   = [t.strip() for t in args.tasks.split(",")   if t.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

    ystar_cache = load_ystar_cache(Path(args.ystar_cache))
    print(f"y* cache: {args.ystar_cache} ({len(ystar_cache)} entries)")

    trained_compressor = None
    if args.compressor_path and "trained_compressor" in methods:
        print(f"Loading trained compressor: {args.compressor_path}")
        trained_compressor = load_compressor(args.compressor_path, device=device).to(device)
        trained_compressor.eval()

    run_merge_eval(
        model=model,
        tokenizer=tokenizer,
        tasks=tasks,
        methods=methods,
        data_dir=Path(args.data_dir),
        output_path=Path(args.output),
        max_examples=args.n,
        start_idx=args.start_idx,
        holdout_stride=args.holdout_stride,
        is_holdout=args.is_holdout,
        device=device,
        ystar_cache=ystar_cache,
        fraction=args.fraction,
        budget=args.budget,
        trained_compressor=trained_compressor,
        eval_max_seq=args.eval_max_seq,
        do_wtv=not args.no_wtv,
        do_fout=not args.no_fout,
        do_gt=not args.no_gt,
    )


if __name__ == "__main__":
    main()
