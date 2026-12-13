"""Detection by true-change band: share of pairs whose 95% interval clears +/-delta (delta = 1
point) on the right side, per k (100, 500), band and method, pooling the efficbench fine-tuned
pairs, our own fine-tunes and the test-bed stage pairs.

Methods are compared on a common pair set: at each k, the pairs where every method has an interval
(`V-optimal + drift 25` has none on some pairs). Each method's figure on its own pairs (every pair
where it has an interval) follows, labelled, for the methods whose set
differs from the common one.

Reads `results/irt/pairs/efficbench_mmlu_{extended,ownruns,testbed}_intervals/predictions.csv`
(from run_intervals.py). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_detection_bands.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402

methods = [
    "random + paired",
    "random + corrected parent model",
    "V-optimal + IRT score gap",
    "MBAT",
    "V-optimal + audit 50",
    "V-optimal + drift 25",
]
parts = []
for ds in judging.POWER_KINDS:
    p = judging.interval_rows(ds, methods)
    parts.append(p[p.k.isin([100, 500])].assign(ds=ds))
p = judging.common_pairs(pd.concat(parts, ignore_index=True), ["ds", "k", "model_id"])
p = p[p.low_95.notna()]
p["band"] = judging.band(p.true_score)
p = p[p.band.notna()]
p["hit"] = judging.detected(p.true_score, p.low_95, p.high_95)


def detection(q):
    r = (100 * q.groupby(["k", "band", "method"], observed=True).hit.mean()).round(0)
    r = r.unstack("method")
    r.columns = [
        c.replace("random + ", "").replace("V-optimal + ", "V-opt ").replace(" parent model", "")
        for c in r.columns
    ]
    return r.to_string()


def pairs_per_band(q):
    q = q.drop_duplicates(["ds", "k", "model_id"])
    return q.groupby(["k", "band", "ds"], observed=True).size().unstack(fill_value=0).to_string()


def pair_set(q):
    return set(map(tuple, q[["ds", "k", "model_id"]].drop_duplicates().to_numpy()))


common = p[p.common]
print("=== common pair set: at each k, the pairs where every method has an interval")
print(detection(common))
print(pairs_per_band(common))
own = [m for m in methods if pair_set(p[p.method == m]) != pair_set(common)]
if own:
    print("\n=== each method on its own pairs (where it has an interval)")
    print("    its set differs from the common one for: " + ", ".join(own))
    print(detection(p[p.method.isin(own)]))
    by_set = {}
    for method in own:
        by_set.setdefault(frozenset(pair_set(p[p.method == method])), []).append(method)
    for group in by_set.values():
        print(f"--- pairs per band, own set of: {', '.join(group)}")
        print(pairs_per_band(p[p.method == group[0]]))
