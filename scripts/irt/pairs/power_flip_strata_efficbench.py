"""Flip strata on efficbench MMLU lineage pairs: propensity of question q = share of the OTHER
lineage roots' tested pairs whose correctness flips on q (leave-root-out). Same strata/allocation as
the test bed (`flip_maps.strata`).

Reads the efficbench answer matrix (through `efficbench_pairs.load_with_parents`) and the pairs in
`results/irt/pairs/efficbench_mmlu_extended_intervals/pairs.csv`. Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_flip_strata_efficbench.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# this folder and scripts/irt
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import judging  # noqa: E402
from efficbench_pairs import load_with_parents  # noqa: E402
from locations import run_folder  # noqa: E402

Y, names, _, _ = load_with_parents()
row = {n: i for i, n in enumerate(names)}
pairs = pd.read_csv(run_folder("extended", "_intervals") / "pairs.csv")
D = np.stack([Y[row[c]] - Y[row[p]] for c, p in zip(pairs.child, pairs.parent, strict=True)])
F = D != 0
res = []
for i, (root, kind) in enumerate(zip(pairs.root, pairs.kind, strict=True)):
    d = D[i].astype(float)
    if d.var() == 0:
        continue
    deff, never, kept, _ = judging.strata_deff(d, F[(pairs.root != root).to_numpy()].mean(0))
    res.append(dict(kind=kind, d=(d != 0).mean(), never=never, kept=kept, deff=deff))
r = pd.DataFrame(res)
print(len(pairs), "pairs,", Y.shape[1], "items")
print(
    r.groupby("kind")
    .agg(
        pairs=("deff", "size"),
        d=("d", "median"),
        never=("never", "median"),
        kept=("kept", "median"),
        deff=("deff", "median"),
        deff25=("deff", lambda x: x.quantile(0.25)),
        deff75=("deff", lambda x: x.quantile(0.75)),
    )
    .round(3)
    .to_string()
)
r["dband"] = pd.cut(r.d, [0, 0.05, 0.1, 0.2, 1])
print(r.groupby("dband", observed=True).deff.agg(["size", "median"]).round(2).to_string())
