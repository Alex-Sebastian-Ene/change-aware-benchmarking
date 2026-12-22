"""Test-bed diagnostics: per base, stage pairs at k=100; chain- and base-level win rule supplements.

Reads `results/irt/pairs/efficbench_mmlu_testbed_intervals/` (from `run_intervals.py testbed`).
Prints to stdout.

    uv run --group irt python scripts/irt/pairs/readout_intervals_testbed.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import run_folder  # noqa: E402

OUT = run_folder("testbed", "_intervals")
pd.set_option("display.width", 250, "display.max_columns", 40)
r = pd.read_csv(OUT / "predictions.csv", low_memory=False)
pairs = pd.read_csv(OUT / "pairs.csv")
r = r.merge(
    pairs[["child", "parent", "evidence"]].rename(columns={"child": "model_id"}),
    on=["model_id", "parent"],
)
st = r[r.kind.str.startswith("stage") & (r.k == 100)].copy()
# base = the stage-1 parent of each chain: stage pairs have parent = base
st["base"] = st.parent
judging.add_intervals(st, (95,))
M = [
    "random + paired",
    "V-optimal + IRT score gap",
    "V-optimal + scaled conformal",
    "MBAT",
    "MBAT, no regression",
    "V-optimal + audit 50",
    "V-optimal + drift 25",
]
print("bases, splits:", st.groupby("base").split.unique().to_dict())
g = st[st.method.isin(M)].groupby(["base", "kind", "method"])
t = pd.DataFrame(
    {
        "signed": g.signed_error.mean() * 100,
        "cov95": g.cov_95.mean(),
        "w95": g.width_95.median() * 100,
        "scale": g.scale.median(),
    }
)
print("--- stage 1\n", t.xs("stage 1", level="kind").unstack("base").round(3).to_string())
print(
    "training parent counts per split (stage pairs):",
    st.groupby(["split", "base"]).model_id.nunique().to_dict(),
)

all_m = [m for m in r.method.unique() if m != "random + paired"]
for unit, label in (
    ("evidence", "chain means (supplementary)"),
    ("base", "base means (supplementary)"),
):
    print(f"\n=== win rule vs paired, {label}, k=100, points")
    for kind in [*judging.STAGES, "all stages"]:
        sub = st if kind == "all stages" else st[st.kind == kind]
        print(f"--- {kind}")
        for m in all_m:
            mm, lo, hi, n = judging.t_interval(sub, m, "random + paired", unit, dropna=False)
            print(
                f"  {m:33s} {mm * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}]  units {n}  "
                f"{judging.verdict(lo, hi, n)}"
            )
