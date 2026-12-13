"""Item 4 check: for targeted ladders, does a per-subject drop test find the damage with fewer
questions than the overall test? Overall: paired test vs 0, 80% power, alpha 0.05 two-sided, uniform
sampling. Per subject: max-drop style, one-sided alpha 0.05/14 (Bonferroni over 14 MMLU-Pro
subjects), questions spread equally over subjects (k/14 each); budget = 14 x questions needed in the
target subject.

Reads the test bed's `variants.csv` and `truth.csv` (folder from locations.py: CABENCH_TESTBED).
Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_subject_test.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locations import testbed  # noqa: E402

TB = str(testbed())
v = pd.read_csv(TB + "/variants.csv")
t = pd.read_csv(TB + "/truth.csv")
t = t[(t.set == "mmlu_pro") & (t.against == "base")]
S = t[t.level == "subject"].subject.nunique()


def k_need(var, gap, N, z):
    n0 = z**2 * var / gap**2
    k = n0 / (1 + (n0 - 1) / N)
    return np.where((gap > 0) & (k < N), k, np.inf)


tv = v[v.kind == "targeted_neuron"][["name", "base", "select", "target"]]
s = t[t.level == "set"].merge(tv, on="name")
sub = t[t.level == "subject"][
    ["name", "subject", "n", "change", "base_only_right", "model_only_right"]
]
s = s.merge(sub, left_on=["name", "target"], right_on=["name", "subject"], suffixes=("", "_s"))
for x in ["", "_s"]:
    s["d" + x] = (s["base_only_right" + x] + s["model_only_right" + x]) / s["n" + x]
    s["var" + x] = s["d" + x] - s["change" + x] ** 2
s["k_overall"] = k_need(s["var"], s.change.abs(), s.n, norm.ppf(0.975) + norm.ppf(0.8))
s["k_subject"] = S * k_need(
    s.var_s, (-s.change_s).clip(lower=0), s.n_s, norm.ppf(1 - 0.05 / S) + norm.ppf(0.8)
)
s["subject_cheaper"] = s.k_subject < s.k_overall
g = s.groupby(["base", "stage"])
print(f"{S} subjects; targeted ladders")
print(
    pd.DataFrame(
        {
            "variants": g.size(),
            "overall chg (pts)": (100 * g.change.median()).round(1),
            "own-subject chg (pts)": (100 * g.change_s.median()).round(1),
            "median k overall": g.k_overall.median().round(-1),
            "median k per-subject": g.k_subject.median().round(-1),
            "per-subject cheaper %": (100 * g.subject_cheaper.mean()).round(0),
            "overall unreachable %": (100 * g.k_overall.apply(lambda x: np.isinf(x).mean())).round(
                0
            ),
            "subject unreachable %": (100 * g.k_subject.apply(lambda x: np.isinf(x).mean())).round(
                0
            ),
        }
    ).to_string()
)
