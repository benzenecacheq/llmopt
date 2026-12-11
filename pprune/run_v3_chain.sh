#!/bin/bash
# Train v3 compressor (logits already complete)
set -e
cd /home/benzene/llmopt/pprune
PY=/home/benzene/miniconda3/envs/llmopt/bin/python

# max_seq=4096 OOMs on V100 32GB (attention matrices without FlashAttention
# are O(N^2); at 4096 tokens they consume ~15GB across 32 layers, leaving no
# room for the forward pass).  max_seq=2048 is the proven-working setting.
# Logits must match: use ystar_logits_2048_n200.pt (computed at max_seq=2048).

echo "=== Waiting for extend_ystar_logits to finish (building ystar_logits_2048_n200.pt) ==="
while pgrep -f "ystar_logits_2048_n200" > /dev/null; do sleep 30; done
echo "Logits ready."

echo ""
echo "=== Starting v3 training (max_seq=2048, n=200) ==="
$PY compress_train.py \
    --model      meta-llama/Llama-3.1-8B \
    --ystar      lb_results_base/ystar_tokens_combined.pt \
    --logits     lb_results_base/ystar_logits_2048_n200.pt \
    --save       compressors/compressor_f35_v3.pt \
    --fraction   0.35 \
    --train_n    200 \
    --holdout_stride 10 \
    --max_seq    2048 \
    --dropout    0.1 \
    --weight_decay 0.01 \
    --lr         1e-4 \
    --epochs     500 \
    --grad_accum 8 \
    --save_every 1

echo ""
echo "=== v3 training complete ==="
