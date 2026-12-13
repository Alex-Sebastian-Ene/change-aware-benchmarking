"""Read-out of run_stopping.py (sequential stopping, with replacement), per dataset, design
and band.

Reads `results/irt/pairs/efficbench_mmlu_<mode>_stopping/stopping.csv` (from run_stopping.py).
Prints to stdout. The main rule's tables come from readout_stopping_wor.py; this one gives
the with-replacement tables.

    uv run --group irt python scripts/irt/pairs/readout_stopping.py extended|ownruns|testbed
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import run_folder  # noqa: E402

MODE = sys.argv[1]
ORDER = [
    "CS (betting)|2000",
    "CS (PrPl-EB)|2000",
    "CS (PrPl-EB)|N",
    "normal, every look|2000",
    "normal, every look|N",
    "normal, fixed k=100|100",
    "normal, fixed k=500|500",
    "normal, fixed k=1000|1000",
]
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 40)

r = judging.read_stopping(run_folder(MODE, "_stopping"), MODE)
subsets = judging.subsets(
    MODE,
    r.kind,
    ownruns={
        "own fine-tune + twin, mapped (1.5B, 7B)": r.kind.isin(["own fine-tune", "twin"])
        & r.mapped,
        "own fine-tune, unmapped (uniform only)": (r.kind == "own fine-tune") & ~r.mapped,
        "efficbench fine-tuned (uniform only)": "fine-tuned",
    },
    efficbench="efficbench fine-tuned (uniform only)",
)
for name, mask in subsets.items():
    if mask.any():
        judging.stopping_tables(name, r[mask], ORDER)
