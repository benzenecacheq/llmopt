#!/usr/bin/env bash
set -e
cd /home/benzene/llmopt/pprune

LOG=lb_results_base/timing_quant.log
OUT=lb_results_base/timing_quant.json

echo "=== run_timing_quant.sh started at $(date) ===" | tee -a "$LOG"

TIMING_PY=/home/benzene/miniconda3/envs/timing_env/bin/python

for MODE in fp16 int8 nf4 fp4; do
    echo "" | tee -a "$LOG"
    echo "--- mode=$MODE started at $(date) ---" | tee -a "$LOG"
    $TIMING_PY time_quant.py \
        --mode "$MODE" \
        --output "$OUT" \
        --device cuda \
        2>&1 | tee -a "$LOG"
    echo "--- mode=$MODE finished at $(date) ---" | tee -a "$LOG"
done

echo "" | tee -a "$LOG"
echo "=== all modes complete at $(date) ===" | tee -a "$LOG"
