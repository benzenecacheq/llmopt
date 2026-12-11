#!/bin/bash
# Chain: wait for y* cache generation → compute logits at 4096 → train v3 (500 epochs)
set -e
cd /home/benzene/llmopt/pprune
PY=/home/benzene/miniconda3/envs/llmopt/bin/python
YSTAR_GEN_OUT=/tmp/claude-1002/-home-benzene-llmopt-pprune/6f7f7111-7f10-4b05-962b-921c56a87127/tasks/buro49rew.output

echo "=== Waiting for y* cache generation (examples 100-199) to finish ==="
until grep -q "Done\." "$YSTAR_GEN_OUT" 2>/dev/null; do
    sleep 60
done
echo "y* cache generation complete."

echo ""
echo "=== Computing top-K logits at max_seq=4096, n=200 ==="
$PY extend_ystar_logits.py \
    --model   meta-llama/Llama-3.1-8B \
    --ystar   lb_results_base/ystar_cache_v4.pt \
    --output  lb_results_base/ystar_logits_4096.pt \
    --max_seq 4096 \
    --n       200

echo ""
echo "=== Training v3: 500 epochs, dropout=0.1, holdout_stride=10, max_seq=4096 ==="
$PY compress_train.py \
    --model          meta-llama/Llama-3.1-8B \
    --ystar          lb_results_base/ystar_cache_v4.pt \
    --logits         lb_results_base/ystar_logits_4096.pt \
    --save           compressors/compressor_f35_v3.pt \
    --fraction       0.35 \
    --train_n        200 \
    --holdout_stride 10 \
    --max_seq        4096 \
    --dropout        0.1 \
    --weight_decay   0.01 \
    --lr             1e-4 \
    --epochs         500 \
    --grad_accum     8 \
    --save_every     1

echo ""
echo "=== Chain complete ==="
