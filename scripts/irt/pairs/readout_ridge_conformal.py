"""The Zhang ridge's conformal interval calibrated on per-row errors instead of per-model seed
means (the pool in `_zhang/`). Read-only on
`results/irt/pairs/efficbench_mmlu_<mode>_zhang/predictions.csv` (from run_liu_zhang.py).
Prints to stdout. Both pools use the protocol's rank rule, the ceil((n + 1) level / 100)-th
smallest score (`cabench.intervals.conformal_quantile`).

    uv run --group irt python scripts/irt/pairs/readout_ridge_conformal.py extended|ownruns|testbed
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locations import run_folder  # noqa: E402

from cabench.intervals import conformal_quantile  # noqa: E402

MODE = sys.argv[1]
P = run_folder(MODE, "_zhang") / "predictions.csv"
METHOD = "random + ridge (Zhang)"
r = pd.read_csv(P, low_memory=False)
r = r[r.method == METHOD].copy()
r["err"] = (r.pred_score - r.true_score).abs()
out = []
for (k, split), g in r.groupby(["k", "split"]):
    other = r[(r.k == k) & (r.split != split)]
    for level in (80, 95):
        row_q = conformal_quantile(other.err, level)
        model_q = conformal_quantile(other.groupby("model_id").err.mean(), level)
        out.append(
            {
                "k": k,
                "split": split,
                "level": level,
                "n": len(g),
                "cov_model_mean": (g.err <= model_q).mean(),
                "cov_row": (g.err <= row_q).mean(),
                "half_model_mean": model_q * 100,
                "half_row": row_q * 100,
            }
        )
o = pd.DataFrame(out)


def w(x):
    return np.average(x, weights=o.loc[x.index, "n"])


t = o.groupby(["level", "k"]).agg(
    cov_model_mean=("cov_model_mean", w),
    cov_row=("cov_row", w),
    half_model_mean=("half_model_mean", "median"),
    half_row=("half_row", "median"),
)
print(
    f"##### {MODE}: {METHOD}, all pairs; coverage pooled over folds; half-widths in points (median "
    "over folds)"
)
print(t.round(3).to_string())

# per subset at k = 100: coverage of both calibrations, and false alarms with the per-row half-width
rows = []
for split, g in r[r.k == 100].groupby("split"):
    other = r[(r.k == 100) & (r.split != split)]
    q95 = conformal_quantile(other.err, 95)
    g = g.assign(cov_row=g.err <= q95, low=g.pred_score - q95, high=g.pred_score + q95)
    rows.append(g)
g = pd.concat(rows)
g["null"] = g.true_score.abs() <= 0.01
g["alarm"] = g.null & ((g.low > 0.01) | (g.high < -0.01))
g["width"] = g.high - g.low
print(
    "--- k = 100, per-row calibration, by kind: 95% coverage, median width (points), false alarms "
    "on |true| <= 1"
)
print(
    g.groupby("kind")
    .agg(
        pairs=("model_id", "nunique"),
        cov95_row=("cov_row", "mean"),
        width95=("width", lambda x: x.median() * 100),
        alarms=("alarm", "sum"),
        null_rows=("null", "sum"),
    )
    .round(3)
    .to_string()
)
