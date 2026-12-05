#!/bin/bash
# Chain: wait for training → smoke test → 200 more epochs
set -e
cd /home/benzene/llmopt/pprune
PY=/home/benzene/miniconda3/envs/llmopt/bin/python

echo "=== Waiting for epoch-100 training to finish ==="
TRAIN_OUT=/tmp/claude-1002/-home-benzene-llmopt-pprune/6f7f7111-7f10-4b05-962b-921c56a87127/tasks/by1sw83k8.output
until grep -q "Training complete" "$TRAIN_OUT" 2>/dev/null; do
    sleep 60
done
echo "Training complete."

echo ""
echo "=== Smoke test (held-out examples 80-99, eval_max_seq=2048) ==="
$PY phrase_merge_eval.py \
    --model           meta-llama/Llama-3.1-8B \
    --ystar_cache     lb_results_base/ystar_cache_v3.pt \
    --tasks           narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench-p \
    --methods         trained_compressor,deletion_c64,merge_fp4,chunk_word128_t20 \
    --fraction        0.35 \
    --output          lb_results_base/phrase_merge_trained_v2_holdout.json \
    --compressor_path compressors/compressor_f35_v2.pt \
    --eval_max_seq    2048 \
    --n               20 \
    --start_idx       80 \
    --no_gt

echo ""
echo "=== Resuming training: epochs 101-300 ==="
$PY compress_train.py \
    --model      meta-llama/Llama-3.1-8B \
    --ystar      lb_results_base/ystar_cache_v3.pt \
    --logits     lb_results_base/ystar_logits_2048.pt \
    --save       compressors/compressor_f35_v2.pt \
    --resume     compressors/compressor_f35_v2.pt \
    --epochs     300 \
    --grad_accum 8 \
    --max_seq    2048 \
    --lr         1e-4

echo ""
echo "=== Full benchmark: trained_compressor vs baselines, holdout 80-99, eval_max_seq=2048 ==="
$PY phrase_merge_eval.py \
    --model           meta-llama/Llama-3.1-8B \
    --ystar_cache     lb_results_base/ystar_cache_v3.pt \
    --tasks           narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench-p \
    --methods         trained_compressor,deletion_c64,merge_fp4,chunk_word128_t20 \
    --fraction        0.35 \
    --output          lb_results_base/phrase_merge_trained_v2_ep300.json \
    --compressor_path compressors/compressor_f35_v2.pt \
    --eval_max_seq    2048 \
    --n               20 \
    --start_idx       80

echo ""
echo "=== Chain complete ==="
