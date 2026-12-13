"""More run_stopping.py tables: range B of the stratified draws and the realised design effect
of the with-replacement Hansen-Hurwitz draw (fixed-k normal widths, flip strata against
uniform, same pairs).

Reads `results/irt/pairs/efficbench_mmlu_<mode>_stopping/stopping.csv` (from run_stopping.py).
Prints to stdout.

    uv run --group irt python scripts/irt/pairs/readout_stopping_extra.py extended|ownruns|testbed
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locations import run_folder  # noqa: E402

MODE = sys.argv[1]
r = pd.read_csv(run_folder(MODE, "_stopping") / "stopping.csv", low_memory=False)
r["width"] = r.high - r.low
strat = r[r.design != "uniform"]
print(MODE, "B by design and kind:")
print(
    strat.groupby(["design", "kind"])
    .B.describe()[["count", "min", "50%", "max"]]
    .round(2)
    .to_string()
)
fixed = r[r.rule.str.startswith("normal, fixed")]
w = fixed.groupby(["design", "rule", "kind", "model_id", "parent"]).width.mean()
rows = []
for design in strat.design.unique():
    for rule in fixed.rule.unique():
        num = w.loc[design, rule]
        den = w.loc["uniform", rule].reindex(num.index)
        ratio = (num / den) ** 2
        for kind, g in ratio.groupby(level="kind"):
            rows.append(
                {
                    "design": design,
                    "kind": kind,
                    "rule": rule,
                    "pairs": len(g),
                    "deff_median": g.median(),
                }
            )
print(
    pd.DataFrame(rows)
    .pivot_table(index=["design", "kind"], columns="rule", values="deff_median")
    .round(3)
    .to_string()
)
