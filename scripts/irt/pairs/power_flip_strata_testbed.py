"""How much would stratifying by flip propensity save for a paired change estimate?
Propensity of question q = share of OTHER ladders' stage-1/2 variants (same base) whose correctness
differs from the base on q (leave-ladder-out). Strata (`flip_maps.strata`): never flipped, then
propensity quintiles of the rest, empty strata dropped. Allocation ~ W_h * sqrt(p_h + floor).
Design effect = stratified variance / uniform variance at the same k (no FPC), using the held-out
pair's true per-question differences.

Reads the test bed's `variants.csv` and `responses_mmlu_pro.npz` (folder from locations.py:
CABENCH_TESTBED). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_flip_strata_testbed.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import testbed  # noqa: E402

TB = str(testbed())
v = pd.read_csv(TB + "/variants.csv")
z = np.load(TB + "/responses_mmlu_pro.npz")
C = z["correct"].astype(np.int8)
names = list(z["models"])
row = {n: i for i, n in enumerate(names)}
out = []
for base, bv in v[v.stage > 0].groupby("base"):
    b = C[row[f"{base}-base"]]
    D = {n: C[row[n]] - b for n in bv.name}  # -1/0/+1 per question
    light = bv[bv.stage.isin([1, 2])]
    F = np.stack([D[n] != 0 for n in light.name])
    lad = light.ladder.values
    for L in bv.ladder.unique():
        m = lad == L
        p = (F.sum(0) - F[m].sum(0)) / (len(lad) - m.sum())  # leave-ladder-out propensity
        for _, r in bv[bv.ladder == L].iterrows():
            d = D[r["name"]].astype(float)
            if d.var() == 0:
                continue
            deff, never, kept, oracle = judging.strata_deff(d, p)
            out.append(
                dict(
                    base=base,
                    stage=r.stage,
                    never_share=never,
                    flips_outside_never=kept,
                    deff=deff,
                    deff_oracle=oracle,
                )
            )
o = pd.DataFrame(out)
g = o.groupby(["base", "stage"])
print(
    pd.DataFrame(
        {
            "pairs": g.size(),
            "never-flip share %": (100 * g.never_share.median()).round(0),
            "flips kept outside it %": (100 * g.flips_outside_never.median()).round(0),
            "design effect (median)": g.deff.median().round(2),
            "deff p25-p75": g.deff.quantile(0.25).round(2).astype(str)
            + "-"
            + g.deff.quantile(0.75).round(2).astype(str),
            "oracle Neyman deff": g.deff_oracle.median().round(2),
        }
    ).to_string()
)
