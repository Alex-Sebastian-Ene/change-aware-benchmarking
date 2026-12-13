"""Detection per method on real changes (|true change| > 1 point): share of pairs whose 95% interval
clears +/-delta on the right side, wrong-direction share and median width, at k = 100 and the
largest k, for the efficbench fine-tuned pairs, our own fine-tunes and the test-bed stages.

Methods are compared on a common pair set: at each k, the pairs where every method has an interval
(`V-optimal + drift 25` has none on some pairs). Each method's figure on its own pairs (every pair
where it has an interval) follows, labelled, for the methods whose set
differs from the common one.

Reads `results/irt/pairs/efficbench_mmlu_{extended,ownruns,testbed}_intervals/predictions.csv`
(from run_intervals.py). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_detection_by_method.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402

D = 0.01
methods = [
    "random + paired",
    "random + corrected parent model",
    "V-optimal + IRT score gap",
    "MBAT",
    "V-optimal + audit 50",
    "V-optimal + drift 25",
    "random + paired estimates",
]
for ds in judging.POWER_KINDS:
    p = judging.common_pairs(judging.interval_rows(ds, methods), ["k", "model_id"])
    p = p[p.low_95.notna()]
    print(f"\n=== {ds}  k values: {sorted(p.k.unique())}")
    p["real"] = p.true_score.abs() > D
    p["hit"] = judging.detected(p.true_score, p.low_95, p.high_95, D)
    p["wrong"] = ((p.true_score > 0) & (p.high_95 < -D)) | ((p.true_score < 0) & (p.low_95 > D))
    p["width"] = p.high_95 - p.low_95
    grp = ["kind"] if ds == "testbed" else []

    def summary(q, grp=grp):
        r = (
            q[q.real]
            .groupby(grp + ["method"])
            .agg(
                detect=("hit", "mean"),
                wrongdir=("wrong", "mean"),
                n=("hit", "size"),
                width=("width", "median"),
            )
        )
        return r.assign(
            detect=lambda x: (100 * x.detect).round(1),
            wrongdir=lambda x: (100 * x.wrongdir).round(2),
            width=lambda x: (100 * x.width).round(1),
        ).to_string()

    for k in [100, max(p.k)]:
        q = p[p.k == k]
        common = q[q.common]
        own = [m for m in methods if set(q[q.method == m].model_id) != set(common.model_id)]
        print(
            f"-- k={k}, real changes (|true|>1pt), common pair set ({common.model_id.nunique()} of "
            f"{q.model_id.nunique()} pairs, where every method has an interval):"
        )
        print(summary(common))
        if own:
            print(f"-- k={k}, each method on its own pairs; its set differs for: {', '.join(own)}")
            print(summary(q[q.method.isin(own)]))
    # true change distribution
    t = p.drop_duplicates("model_id")
    print(
        "true |change| quantiles (pts):",
        (100 * t.true_score.abs()).quantile([0.25, 0.5, 0.75]).round(2).tolist(),
        " share >1pt:",
        round(t.real.mean(), 3),
        " n:",
        len(t),
    )
