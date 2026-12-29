#!/usr/bin/env python3
"""Full-context GT accuracy: old prompts vs. the two fixed truncation modes."""
import json
from pathlib import Path
from longbench_eval import DATASET2SCORER

ARMS = {
    "old":    "lb_results_base/gt_instruct_llama_b256/checkpoint.json",
    "left":   "lb_results_base/trunc_test_left/checkpoint.json",
    "middle": "lb_results_base/trunc_test_middle/checkpoint.json",
}
data = {a: json.loads(Path(p).read_text()) for a, p in ARMS.items()}
keys = [k for k in data["middle"] if k.endswith("|full") and all(k in d for d in data.values())]
tasks = sorted({k.split("|")[0] for k in keys})
print(f"{'task':24}{'n':>5}" + "".join(f"{a:>9}" for a in ARMS))
means = {a: [] for a in ARMS}
for t in tasks:
    ks = [k for k in keys if k.split("|")[0] == t]
    row = f"{t:24}{len(ks):>5}"
    for a, d in data.items():
        v = 100 * sum(DATASET2SCORER[t](d[k]["prediction"], d[k]["answers"]) for k in ks) / len(ks)
        means[a].append(v)
        row += f"{v:>9.1f}"
    print(row)
if tasks:
    print(f"{'mean':29}" + "".join(f"{sum(v)/len(v):>9.1f}" for v in means.values()))
