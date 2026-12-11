"""
Train a prompt compressor using WTV as the differentiable loss.

Architecture: cross-attention compressor
  - Takes N frozen token embeddings as input (from the LLM embedding table)
  - Produces K = floor(fraction * N) compressed embeddings
  - K compressed embeddings are fed into the frozen LLM via inputs_embeds
  - Teacher-forced decode against cached y* tokens
  - Loss: WTV = Σ_t H(p_full_t) · TV(p_full_t, p_comp_t) / Σ_t H(p_full_t)
    where TV is approximated via top-K logits from the pre-cached logits file

Requires extend_ystar_logits.py to have been run first.

Usage:
    python compress_train.py \\
        --model  meta-llama/Llama-3.1-8B \\
        --ystar  lb_results_base/ystar_cache_v3.pt \\
        --logits lb_results_base/ystar_logits_v1.pt \\
        --data   lb_data_raw/data \\
        --save   compressors/compressor_f35_e20.pt \\
        --fraction 0.35 \\
        [--d_inner 1024] [--n_heads 8] [--n_layers 4] [--max_budget 2048] \\
        [--lr 1e-4] [--epochs 20] [--n 100] [--tasks narrativeqa,hotpotqa,...]
"""
import argparse, json, math, os, random, time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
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


# ---------------------------------------------------------------------------
# Compressor model
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps    = eps

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * x / rms


class CrossAttentionLayer(nn.Module):
    """Single cross-attention layer: queries attend to context, then FFN."""

    def __init__(self, d: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.d_head  = d // n_heads

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.ff_up   = nn.Linear(d, d * ffn_mult, bias=False)
        self.ff_gate = nn.Linear(d, d * ffn_mult, bias=False)
        self.ff_down = nn.Linear(d * ffn_mult, d, bias=False)

        self.norm_q  = RMSNorm(d)
        self.norm_kv = RMSNorm(d)
        self.norm_ff = RMSNorm(d)
        self.drop    = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        # q: [B, K, d]   kv: [B, N, d]
        B, K, d = q.shape
        N = kv.shape[1]

        q_n  = self.norm_q(q)
        kv_n = self.norm_kv(kv)

        Q  = self.q_proj(q_n).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        Kp = self.k_proj(kv_n).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        V  = self.v_proj(kv_n).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        attn = F.scaled_dot_product_attention(Q, Kp, V)
        attn = attn.transpose(1, 2).contiguous().view(B, K, d)
        q = q + self.drop(self.o_proj(attn))

        # SwiGLU FFN with dropout on residual
        h = self.norm_ff(q)
        q = q + self.drop(self.ff_down(F.silu(self.ff_gate(h)) * self.ff_up(h)))
        return q


class PromptCompressor(nn.Module):
    """
    Maps N token embeddings → K compressed embeddings (K = floor(fraction * N)).

    Parameters
    ----------
    d_model : int   hidden size of the target LLM (input/output dimension)
    d_inner : int   compressor's internal width (smaller = fewer params)
    n_heads : int   attention heads in each cross-attention layer
    n_layers: int   number of cross-attention layers
    max_budget: int maximum K (pre-allocate query slots up to this size)
    max_seq : int   maximum input N (for positional embeddings)
    """

    def __init__(
        self,
        d_model:    int = 4096,
        d_inner:    int = 1024,
        n_heads:    int = 8,
        n_layers:   int = 4,
        max_budget: int = 2048,
        max_seq:    int = 8192,
        dropout:    float = 0.0,
    ):
        super().__init__()
        self.d_model    = d_model
        self.d_inner    = d_inner
        self.n_heads    = n_heads
        self.n_layers   = n_layers
        self.max_budget = max_budget
        self.dropout_p  = dropout

        # Project LLM embeddings down to d_inner for cross-attention
        self.in_proj    = nn.Linear(d_model, d_inner, bias=False)
        # Positional encoding for the input sequence (LLM embed_tokens has no pos info)
        self.in_pos_emb = nn.Embedding(max_seq, d_inner)
        self.in_norm    = RMSNorm(d_inner)

        # Learnable output query slots — one per budget position
        self.query_slots = nn.Embedding(max_budget, d_inner)

        self.layers = nn.ModuleList([
            CrossAttentionLayer(d_inner, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])

        # Project back up to d_model so the LLM receives the right dimension
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.query_slots.weight, std=0.02)
        nn.init.normal_(self.in_pos_emb.weight,  std=0.02)
        for name, p in self.named_parameters():
            if "proj" in name and p.dim() == 2:
                nn.init.xavier_uniform_(p)

    def forward(self, input_embeds: torch.Tensor, budget: int) -> torch.Tensor:
        """
        Parameters
        ----------
        input_embeds : [1, N, d_model] — from frozen LLM embed_tokens (detached)
        budget       : K = floor(fraction * N)

        Returns
        -------
        [1, K, d_model] — compressed embeddings ready for LLM inputs_embeds
        """
        B, N, _ = input_embeds.shape
        device   = input_embeds.device

        # Project input and add positional encoding
        pos_ids = torch.arange(N, device=device)
        x = self.in_norm(self.in_proj(input_embeds) + self.in_pos_emb(pos_ids))  # [1, N, d_inner]

        # K query slots
        q_ids   = torch.arange(budget, device=device)
        queries = self.query_slots(q_ids).unsqueeze(0)  # [1, K, d_inner]

        for layer in self.layers:
            queries = layer(queries, x)

        # Project back to LLM dimension
        out = self.out_norm(self.out_proj(queries))  # [1, K, d_model]
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# WTV loss
# ---------------------------------------------------------------------------

def wtv_loss(
    logits_comp:    torch.Tensor,  # [n_gen, V] — from frozen LLM, grad-enabled
    topk_indices:   torch.Tensor,  # [n_gen, K] int32 — cached from full model
    topk_log_probs: torch.Tensor,  # [n_gen, K] fp16
    h_steps:        torch.Tensor,  # [n_gen] fp16 — entropy H(p_full) per step
    tail_log_prob:  torch.Tensor,  # [n_gen] fp16 — log(tail mass of p_full)
) -> torch.Tensor:
    """
    WTV = Σ_t H(p_full_t) · TV(p_full_t, p_comp_t) / Σ_t H(p_full_t)

    TV is approximated via the top-K positions of p_full:
        TV ≈ (1/2) Σ_{k in top-K} |p_full_k - p_comp_k|
           + (1/2) |tail_p_full - tail_p_comp|

    Both terms are differentiable with respect to logits_comp.
    H(p_full) is a constant (cached) so it only acts as a step-level weight.
    """
    device = logits_comp.device

    p_comp = F.softmax(logits_comp, dim=-1)             # [n_gen, V]
    p_full_topk = topk_log_probs.to(device).float().exp()  # [n_gen, K]
    idx         = topk_indices.to(device).long()           # [n_gen, K]

    p_comp_topk = p_comp.gather(-1, idx)                # [n_gen, K]

    # Tail masses
    tail_p_full = tail_log_prob.to(device).float().exp()          # [n_gen]
    tail_p_comp = (1.0 - p_comp_topk.sum(-1)).clamp(min=0.0)      # [n_gen]

    tv_topk = 0.5 * (p_full_topk - p_comp_topk).abs().sum(-1)    # [n_gen]
    tv_tail = 0.5 * (tail_p_full - tail_p_comp).abs()            # [n_gen]
    tv      = tv_topk + tv_tail                                    # [n_gen]

    h = h_steps.to(device).float()
    loss = (h * tv).sum() / h.sum().clamp(min=1e-9)
    return loss


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def load_logits_cache(path: Path) -> dict:
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(
        f"Logits cache not found: {path}\n"
        "Run extend_ystar_logits.py first."
    )


def build_training_examples(
    tasks: list,
    dataset_map: dict,
    ystar_cache: dict,
    logits_cache: dict,
    tokenizer,
    fraction: float,
    max_examples: int,
    max_seq_full: dict,
    default_max_seq_full: int,
    max_seq: int = 4096,
    start_idx: int = 0,
    holdout_stride: int = 0,
    is_holdout: bool = False,
):
    """
    Return list of dicts, one per (task, idx), with everything pre-fetched.

    holdout_stride > 0: when is_holdout=False, skip idx where idx % holdout_stride == 0
                        when is_holdout=True,  keep  only idx where idx % holdout_stride == 0
    """
    examples = []
    for task in tasks:
        dataset  = dataset_map.get(task, [])
        template = DATASET2PROMPT.get(task, "{context}{input}")
        task_max = min(max_seq, max_seq_full.get(task, default_max_seq_full))
        end_idx  = min(start_idx + max_examples, len(dataset))

        for idx in range(start_idx, end_idx):
            if holdout_stride > 0:
                is_holdout_ex = (idx % holdout_stride == 0)
                if is_holdout and not is_holdout_ex:
                    continue
                if not is_holdout and is_holdout_ex:
                    continue

            key = cache_key(task, idx)
            if key not in ystar_cache or key not in logits_cache:
                continue

            ex = dataset[idx]
            prompt = template.format(
                context=ex.get("context", "").replace("NEWLINE_CHAR", "\n"),
                input  =ex.get("input",   "").replace("NEWLINE_CHAR", "\n"),
            )
            full_ids = tokenizer.encode(
                prompt, add_special_tokens=True, return_tensors="pt"
            )
            full_ids = full_ids[:, -task_max:]

            ystar_tokens = ystar_cache[key]["tokens"]           # int64 [n_gen]
            lc = logits_cache[key]

            examples.append({
                "task":           task,
                "idx":            idx,
                "full_ids":       full_ids,
                "ystar_tokens":   ystar_tokens,
                "topk_indices":   lc["topk_indices"],
                "topk_log_probs": lc["topk_log_probs"],
                "h_steps":        lc["h_steps"],
                "tail_log_prob":  lc["tail_log_prob"],
                "fraction":       fraction,
            })

    return examples


def train(
    model,
    compressor: PromptCompressor,
    examples: list,
    optimizer,
    scheduler,
    n_epochs: int,
    device: str,
    save_path: Path,
    log_every: int = 50,
    grad_accum: int = 1,
    start_epoch: int = 1,
    best_loss: float = float("inf"),
    save_every: int = 1,
):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    compressor.train()

    # Enable gradient checkpointing on the frozen LLM to reduce activation memory
    model.gradient_checkpointing_enable()

    global_step = 0
    accum_loss  = 0.0

    for epoch in range(start_epoch, n_epochs + 1):
        random.shuffle(examples)
        epoch_loss = 0.0
        t0 = time.time()

        optimizer.zero_grad()

        for i, ex in enumerate(examples):
            full_ids     = ex["full_ids"].to(device)      # [1, N]
            ystar_tokens = ex["ystar_tokens"].to(device)  # [n_gen]
            N    = full_ids.shape[1]
            budget = max(1, int(N * ex["fraction"]))

            # Frozen embedding lookup (no gradient needed)
            with torch.no_grad():
                input_embeds = model.model.embed_tokens(full_ids)   # [1, N, d_model] fp16
                ystar_embeds = model.model.embed_tokens(            # [1, n_gen-1, d_model] fp16
                    ystar_tokens[:-1].unsqueeze(0)
                )

            # Compressor runs in fp32; input cast up, output cast back down for the LLM
            comp_embeds = compressor(input_embeds.detach().float(), budget)  # [1, K, d_model] fp32

            # Build teacher-forced sequence: [compressed | y* prefix]
            full_embeds = torch.cat(
                [comp_embeds.half(), ystar_embeds.detach()], dim=1
            )  # [1, K + n_gen - 1, d_model] fp16

            # LLM forward (frozen; backprop flows to comp_embeds)
            out    = model(inputs_embeds=full_embeds, use_cache=False)
            n_gen  = ystar_tokens.shape[0]
            # Logit at position budget-1 (last compressed slot) predicts ystar[0];
            # logit at position budget+n_gen-2 predicts ystar[n_gen-1].
            logits = out.logits[0, budget - 1 : budget + n_gen - 1]  # [n_gen, V]

            loss = wtv_loss(
                logits_comp    = logits,
                topk_indices   = ex["topk_indices"],
                topk_log_probs = ex["topk_log_probs"],
                h_steps        = ex["h_steps"],
                tail_log_prob  = ex["tail_log_prob"],
            )

            # Scale loss so effective LR is independent of grad_accum
            (loss / grad_accum).backward()
            accum_loss += loss.item()
            epoch_loss += loss.item()

            is_last = (i == len(examples) - 1)
            if (i + 1) % grad_accum == 0 or is_last:
                nn.utils.clip_grad_norm_(compressor.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % log_every == 0:
                    avg = accum_loss / (log_every * grad_accum)
                    print(
                        f"  ep={epoch}  step={global_step}"
                        f"  loss={loss.item():.4f}  avg={avg:.4f}"
                        f"  lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                    accum_loss = 0.0

        avg_epoch = epoch_loss / len(examples)
        elapsed   = time.time() - t0
        print(
            f"Epoch {epoch}/{n_epochs}  avg_loss={avg_epoch:.4f}"
            f"  time={elapsed/60:.1f}min",
            flush=True,
        )

        if save_every > 0 and epoch % save_every == 0:
            _save(compressor, save_path, epoch=epoch, loss=avg_epoch)
            if avg_epoch < best_loss:
                best_loss = avg_epoch
                print(f"  → saved best ({save_path})", flush=True)
            else:
                print(f"  → saved checkpoint ({save_path})", flush=True)
        elif avg_epoch < best_loss:
            best_loss = avg_epoch
            _save(compressor, save_path, epoch=epoch, loss=avg_epoch)
            print(f"  → saved best ({save_path})", flush=True)

    model.gradient_checkpointing_disable()
    return best_loss


def _save(compressor, path: Path, epoch: int, loss: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":      epoch,
        "loss":       loss,
        "state_dict": compressor.state_dict(),
        "config": {
            "d_model":    compressor.d_model,
            "d_inner":    compressor.d_inner,
            "n_heads":    compressor.n_heads,
            "n_layers":   compressor.n_layers,
            "max_budget": compressor.max_budget,
            "max_seq":    compressor.in_pos_emb.num_embeddings,
            "dropout":    compressor.dropout_p,
        },
    }, path)


def load_compressor(path: Path, device: str = "cpu") -> PromptCompressor:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg  = dict(ckpt["config"])
    if "max_seq" not in cfg:
        cfg["max_seq"] = ckpt["state_dict"]["in_pos_emb.weight"].shape[0]
    cfg.setdefault("n_heads",  8)
    cfg.setdefault("n_layers", 4)
    cfg.setdefault("dropout",  0.0)
    comp = PromptCompressor(**cfg)
    comp.load_state_dict(ckpt["state_dict"])
    return comp


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",    default="meta-llama/Llama-3.1-8B")
    p.add_argument("--ystar",    default="lb_results_base/ystar_cache_v3.pt")
    p.add_argument("--logits",   default="lb_results_base/ystar_logits_v1.pt")
    p.add_argument("--data",     default="lb_data_raw/data")
    p.add_argument("--save",     default="compressors/compressor_f35.pt")
    p.add_argument("--tasks",    default=",".join(ENGLISH_TASKS))
    p.add_argument("--fraction",   type=float, default=0.35)
    p.add_argument("--train_n",        type=int,   default=200,
                   help="Max examples per task (use all available up to this)")
    p.add_argument("--start_idx",      type=int,   default=0)
    p.add_argument("--holdout_stride", type=int,   default=10,
                   help="Hold out every Nth example (idx %% stride == 0). 0 = no holdout.")
    p.add_argument("--n",              type=int,   default=None,
                   help="Deprecated alias for --train_n")
    # Compressor architecture
    p.add_argument("--d_inner",    type=int, default=1024)
    p.add_argument("--n_heads",    type=int, default=8)
    p.add_argument("--n_layers",   type=int, default=4)
    p.add_argument("--max_budget", type=int, default=2048)
    p.add_argument("--max_seq",    type=int,   default=4096)
    p.add_argument("--dropout",    type=float, default=0.1,
                   help="Dropout on attention and FFN residuals")
    # Training
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--log_every",  type=int,   default=50)
    p.add_argument("--grad_accum",   type=int,   default=1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--save_every",   type=int,   default=1,
                   help="Save checkpoint every N epochs for reliable stop/resume (0 = only on best loss)")
    p.add_argument("--resume",       default=None,
                   help="Resume training from this checkpoint path")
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

    ystar_cache  = load_ystar_cache(Path(args.ystar))
    logits_cache = load_logits_cache(Path(args.logits))
    print(f"y* cache:     {len(ystar_cache)} entries")
    print(f"logits cache: {len(logits_cache)} entries")

    # Pre-load datasets
    dataset_map = {}
    for task in tasks:
        df = Path(args.data) / f"{task}.jsonl"
        if df.exists():
            with open(df) as f:
                dataset_map[task] = [json.loads(l) for l in f if l.strip()]

    train_n = args.n if args.n is not None else args.train_n

    examples = build_training_examples(
        tasks=tasks,
        dataset_map=dataset_map,
        ystar_cache=ystar_cache,
        logits_cache=logits_cache,
        tokenizer=tokenizer,
        fraction=args.fraction,
        max_examples=train_n,
        max_seq_full=TASK_MAX_SEQ_FULL,
        default_max_seq_full=DEFAULT_MAX_SEQ_FULL,
        max_seq=args.max_seq,
        start_idx=args.start_idx,
        holdout_stride=args.holdout_stride,
        is_holdout=False,
    )
    print(f"Training examples: {len(examples)}  (holdout_stride={args.holdout_stride})")

    start_epoch  = 1
    resumed_best = float("inf")
    if args.resume:
        print(f"Resuming from: {args.resume}")
        compressor = load_compressor(args.resume, device=device).to(device=device, dtype=torch.float32)
        ckpt_meta  = torch.load(args.resume, map_location="cpu", weights_only=True)
        start_epoch  = ckpt_meta["epoch"] + 1
        resumed_best = ckpt_meta["loss"]
        print(f"  → epoch {ckpt_meta['epoch']}, loss {ckpt_meta['loss']:.4f}; continuing from epoch {start_epoch}")
    else:
        compressor = PromptCompressor(
            d_model    = model.config.hidden_size,
            d_inner    = args.d_inner,
            n_heads    = args.n_heads,
            n_layers   = args.n_layers,
            max_budget = args.max_budget,
            max_seq    = args.max_seq + 100,
            dropout    = args.dropout,
        ).to(device=device, dtype=torch.float32)
    print(f"Compressor params: {compressor.n_params():,}")

    effective_steps = (len(examples) // args.grad_accum) * args.epochs
    optimizer = torch.optim.AdamW(
        compressor.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=effective_steps, eta_min=args.lr / 10
    )

    best_loss = train(
        model=model,
        compressor=compressor,
        examples=examples,
        optimizer=optimizer,
        scheduler=scheduler,
        n_epochs=args.epochs,
        device=device,
        save_path=Path(args.save),
        log_every=args.log_every,
        grad_accum=args.grad_accum,
        start_epoch=start_epoch,
        best_loss=resumed_best,
        save_every=args.save_every,
    )
    print(f"Training complete. Best WTV loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
