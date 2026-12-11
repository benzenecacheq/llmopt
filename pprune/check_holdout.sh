#!/bin/bash
# Interrupt training, run holdout eval, print summary, remind you to resume.
#
# Usage:
#   ./check_holdout.sh                   # auto-finds running compress_train.py
#   ./check_holdout.sh --no-kill         # skip the kill step (training already stopped)
#
# After this script finishes, resume training with:
#   nohup <the resume command printed at the end> >> /tmp/train_v3.log 2>&1 &

set -e
cd /home/benzene/llmopt/pprune
PY=/home/benzene/miniconda3/envs/llmopt/bin/python

CKPT=compressors/compressor_f35_v3.pt
YSTAR=lb_results_base/ystar_tokens_combined.pt
TASKS=narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench-p

NO_KILL=0
for arg in "$@"; do
    [[ "$arg" == "--no-kill" ]] && NO_KILL=1
done

# --- Step 1: find and kill training process ---
TRAIN_PID=$(pgrep -f "compress_train.py" || true)

if [[ -n "$TRAIN_PID" && $NO_KILL -eq 0 ]]; then
    echo "=== Stopping training (PID $TRAIN_PID) ==="
    kill "$TRAIN_PID"
    echo -n "  Waiting for clean exit..."
    while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 1; done
    echo " done."
elif [[ $NO_KILL -eq 1 ]]; then
    echo "=== Skipping kill (--no-kill) ==="
else
    echo "=== No running compress_train.py found — proceeding with existing checkpoint ==="
fi

# --- Step 2: check checkpoint exists ---
if [[ ! -f "$CKPT" ]]; then
    echo "ERROR: checkpoint not found at $CKPT"
    exit 1
fi

EPOCH=$($PY -c "import torch; m=torch.load('$CKPT', map_location='cpu', weights_only=True); print(m['epoch'])")
LOSS=$($PY  -c "import torch; m=torch.load('$CKPT', map_location='cpu', weights_only=True); print(f\"{m['loss']:.4f}\")")
echo ""
echo "=== Checkpoint: epoch=$EPOCH  train_loss=$LOSS ==="

# --- Step 3: run holdout eval ---
OUTFILE=lb_results_base/phrase_merge_v3_holdout_ep${EPOCH}.json
echo ""
echo "=== Running holdout eval → $OUTFILE ==="
echo "    (holdout_stride=10, is_holdout: idx 0,10,20,...,190 only; no GT)"

$PY phrase_merge_eval.py \
    --model           meta-llama/Llama-3.1-8B \
    --ystar_cache     "$YSTAR" \
    --tasks           "$TASKS" \
    --methods         trained_compressor,chunk_word128_t20,deletion_c64 \
    --fraction        0.35 \
    --compressor_path "$CKPT" \
    --eval_max_seq    4096 \
    --holdout_stride  10 \
    --is_holdout \
    --n               200 \
    --no_gt \
    --output          "$OUTFILE"

# --- Step 4: print summary ---
echo ""
echo "=== Results: epoch=$EPOCH ==="
$PY - <<'PYEOF'
import json, sys, os, glob

# find the most recent holdout file
files = sorted(glob.glob("lb_results_base/phrase_merge_v3_holdout_ep*.json"))
if not files:
    print("No holdout result files found.")
    sys.exit(0)
path = files[-1]
ep   = path.split("_ep")[1].replace(".json", "")

d = json.load(open(path))

METHODS = ["trained_compressor", "chunk_word128_t20", "deletion_c64"]
LABELS  = {"trained_compressor": "Compressor",
           "chunk_word128_t20":  "phr128 (del)",
           "deletion_c64":       "Deletion-64"}

wtv_by_method = {m: [] for m in METHODS}
for k, v in d.items():
    if not k.startswith("WTV|"):
        continue
    _, task, method, idx = k.split("|")
    if method in wtv_by_method and isinstance(v, float):
        wtv_by_method[method].append(v)

print(f"  {'Method':<20}  {'n':>5}  {'WTV':>8}")
print(f"  {'-'*20}  {'-----':>5}  {'--------':>8}")
comp_wtv = None
for m in METHODS:
    vals = wtv_by_method[m]
    if not vals:
        print(f"  {LABELS[m]:<20}  {'—':>5}  {'—':>8}")
        continue
    mean = sum(vals) / len(vals)
    if m == "trained_compressor":
        comp_wtv = mean
    print(f"  {LABELS[m]:<20}  {len(vals):>5}  {mean:>8.4f}")

del_vals = wtv_by_method.get("deletion_c64", [])
del_mean = sum(del_vals) / len(del_vals) if del_vals else None
if comp_wtv is not None and del_mean is not None:
    pct = (del_mean - comp_wtv) / del_mean * 100
    sign = "better" if pct > 0 else "WORSE"
    print(f"\n  Compressor vs deletion: {pct:+.1f}% ({sign})")
    if comp_wtv > del_mean:
        print("  *** OVERFITTING — compressor is worse than deletion baseline ***")
PYEOF

# --- Step 5: resume command ---
echo ""
echo "=== To resume training: ==="
echo ""
echo "  nohup $PY compress_train.py \\"
echo "      --model      meta-llama/Llama-3.1-8B \\"
echo "      --ystar      $YSTAR \\"
echo "      --logits     lb_results_base/ystar_logits_4096.pt \\"
echo "      --save       $CKPT \\"
echo "      --resume     $CKPT \\"
echo "      --fraction   0.35 --train_n 200 --holdout_stride 10 \\"
echo "      --max_seq    4096 --dropout 0.1 --weight_decay 0.01 \\"
echo "      --lr         1e-4 --epochs 500 --grad_accum 8 --save_every 1 \\"
echo "      >> /tmp/train_v3.log 2>&1 &"
echo ""
