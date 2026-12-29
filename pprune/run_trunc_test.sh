#!/usr/bin/env bash
# Full-context Llama-3.1-8B-Instruct baseline with the truncation fix (needs one GPU).
# "left" keeps the chat header; "middle" also keeps the opening task instructions.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/benzene/miniconda3/envs/llmopt/bin/python}
TASKS=hotpotqa,musique,passage_retrieval_en,repobench-p,multifieldqa_en,triviaqa
for mode in left middle; do
    "$PY" gt_eval_instruct.py --instruct --methods full --n 100 \
        --tasks "$TASKS" --truncate "$mode" \
        --output "lb_results_base/trunc_test_$mode/"
done
"$PY" compare_trunc_test.py
