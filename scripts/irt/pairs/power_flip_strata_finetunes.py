"""Transfer check: flip propensity learned on the test bed (all ladders, stages 1-2, same base) used
to stratify the fine-tune checkpoints' paired change on MMLU-Pro exam. Also a within-fine-tune
version: propensity from the OTHER runs' checkpoints of the same base (leave-run-out).

Strata come from `flip_maps.strata` (never flipped, quintiles of the rest; empty strata, from
tied quintile edges, are dropped). A checkpoint's other runs are the same base's checkpoints with a
different `recipe_id` in the fine-tune package's `models.csv`: the seed-1 retrain of a recipe
(same `recipe_id`, `seed` 1) is a near-twin of its seed-0 run, so the two never map each other.

Reads the test bed's `variants.csv` and `responses_mmlu_pro.npz`, and the fine-tune package's
`responses_mmlu_pro_exam.npz` and `models.csv` (folders from locations.py: CABENCH_TESTBED,
CABENCH_FINETUNE). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/power_flip_strata_finetunes.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import finetune, testbed  # noqa: E402

TB, FT = str(testbed()), str(finetune())
tv = pd.read_csv(TB + "/variants.csv")
tz = np.load(TB + "/responses_mmlu_pro.npz")
tq = np.array([str(q) for q in tz["questions"]])
trow = {n: i for i, n in enumerate(tz["models"])}
fz = np.load(FT + "/responses_mmlu_pro_exam.npz")
print("ft keys", fz.files)
fq = np.array([str(q) for q in fz["questions"]])
fm = list(fz["models"])
fC = fz["correct"]
models = pd.read_csv(FT + "/models.csv")
print(models.columns.tolist())
common, ti, fi = np.intersect1d(tq, fq, return_indices=True)
print("common questions", len(common), "of", len(fq))

tb = tz["correct"][:, ti].astype(int)
recipe = models.set_index("model").recipe_id
rows = []
for base_tb, base_ft in [("qwen2.5-1.5b", "qwen2.5-1.5b-base"), ("qwen2.5-7b", "qwen2.5-7b-base")]:
    b = tb[trow[f"{base_tb}-base"]]
    light = tv[(tv.base == base_tb) & tv.stage.isin([1, 2])]
    p_tb = np.mean([tb[trow[n]] != b for n in light.name], axis=0)
    fb = fC[fm.index(base_ft), fi].astype(int)
    kids = [
        m
        for m in fm
        if m.startswith(base_ft.replace("-base", ""))
        and m != base_ft
        and "twin" not in m
        and not any(t in m for t in ["neuron", "head", "ablat"])
    ]
    for (run, rid), seed in (
        models[models.model.isin(kids)].groupby(["run", "recipe_id"]).seed.first().items()
    ):
        print(f"  {base_ft}: run {run}, recipe {rid}, seed {seed:.0f}")
    F = {m: fC[fm.index(m), fi].astype(int) - fb for m in kids}
    for m in kids:
        d = F[m].astype(float)
        if d.var() == 0:
            continue
        deff_tb, nev_tb, kept_tb, _ = judging.strata_deff(d, p_tb)
        others = [F[o] != 0 for o in kids if recipe[o] != recipe[m]]
        rec = dict(
            base=base_ft,
            model=m,
            d=(d != 0).mean(),
            change=d.mean(),
            deff_testbed=deff_tb,
            never_tb=nev_tb,
            kept_tb=kept_tb,
        )
        if others:
            deff_ft, nev_ft, kept_ft, _ = judging.strata_deff(d, np.mean(others, axis=0))
            rec |= dict(deff_other_runs=deff_ft, never_ft=nev_ft, kept_ft=kept_ft)
        rows.append(rec)
o = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(
    o.groupby("base")[
        ["d", "deff_testbed", "never_tb", "kept_tb", "deff_other_runs", "never_ft", "kept_ft"]
    ]
    .median()
    .round(3)
    .to_string()
)
print(
    o[["model", "d", "change", "deff_testbed", "kept_tb", "deff_other_runs", "kept_ft"]]
    .round(3)
    .to_string()
)
