"""Detection floor per budget from discordance, paired random sampling without replacement.
Floor A (MDAD): smallest |change| detectable vs 0 at 80% power, 95% two-sided.
Floor B: smallest |change| for which the 95% interval clears +-delta (delta = 1 pt) with 80% power.

Reads the fine-tune package's `report/changes.csv` and `report/repeats.csv` and the test bed's
`truth.csv` (folders from locations.py: CABENCH_FINETUNE, CABENCH_TESTBED). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_detection_floor.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locations import finetune, testbed  # noqa: E402

FT, TB = str(finetune()), str(testbed())
Z = 1.959964 + 0.841621
DELTA = 0.01
K = [100, 200, 500, 1000, 2000, 5000]
COLUMNS = ["src", "set", "n", "change", "base_only_right", "model_only_right"]


def rows():
    c = pd.read_csv(FT + "/report/changes.csv")
    c = c[(c.level == "set") & (c.format == "exam") & c.set.isin(["mmlu_pro", "mmlu"])]
    c["group"] = np.where(c.unit.notna(), "ablation copy (13)", "fine-tune checkpoint")
    out = [c.assign(src=c.group)[COLUMNS]]
    r = pd.read_csv(FT + "/report/repeats.csv")
    r = r[(r.level == "set") & (r.format == "exam") & r.set.isin(["mmlu_pro", "mmlu"])]
    out.append(
        r.assign(src=np.where(r.repeat == "twin", "twin (null)", "seed 1 vs seed 0"))[COLUMNS]
    )
    t = pd.read_csv(TB + "/truth.csv", usecols=["against", "level", "stage", *COLUMNS[1:]])
    t = t[(t.level == "set") & (t.against == "base")]
    out.append(t.assign(src="test bed stage " + t.stage.astype(int).astype(str))[COLUMNS])
    return pd.concat(out, ignore_index=True)


d = rows()
d["d"] = (d.base_only_right + d.model_only_right) / d.n
d["var"] = d.d - d.change**2


def se(var, k, N):
    return np.sqrt(var / k * (N - k) / (N - 1))


def k_needed(var, gap, N):
    n0 = (Z**2) * var / gap**2
    return np.where(gap > 0, np.minimum(N, n0 / (1 + (n0 - 1) / N)), np.inf)


d["k_any"] = k_needed(d["var"], d.change.abs(), d.n)
d["k_delta"] = k_needed(d["var"], d.change.abs() - DELTA, d.n)
d["k_delta"] = np.where(d.k_delta >= d.n, np.inf, d.k_delta)  # not reachable inside the benchmark
pd.set_option("display.width", 250)
for s in ["mmlu_pro", "mmlu"]:
    x = d[d.set == s]
    print(f"\n===== {s}  (N = {int(x.n.median())})")
    g = x.groupby("src")
    tab = pd.DataFrame(
        {
            "pairs": g.size(),
            "median d %": (100 * g.d.median()).round(1),
            "median |chg| pts": (100 * g.change.apply(lambda v: v.abs().median())).round(2),
        }
    )
    for k in K:
        tab[f"A@{k}"] = (100 * Z * g.apply(lambda v, k=k: se(v.d.median(), k, v.n.median()))).round(
            1
        )
    tab["A@full-1/2"] = (
        100 * Z * g.apply(lambda v: se(v.d.median(), int(v.n.median() / 2), v.n.median()))
    ).round(1)
    print(
        "Floor A = smallest change (pts) detectable vs 0 at 80% power, at the group's median "
        "discordance:"
    )
    print(tab.to_string())
    tb = pd.DataFrame({"pairs": g.size()})
    for k in [100, 500, 1000, 2000, 5000]:
        tb[f"B ok@{k} %"] = (100 * g.apply(lambda v, k=k: (v.k_delta <= k).mean())).round(0)
    tb["B ever %"] = (100 * g.apply(lambda v: np.isfinite(v.k_delta).mean())).round(0)
    tb["median k for >1pt verdict"] = g.k_delta.median().round(-1)
    tb["median k vs 0"] = g.k_any.median().round(-1)
    print(
        "Share of pairs whose change clears +-1 pt with 80% power by budget k (Floor B); budget "
        "needed:"
    )
    print(tb.to_string())
