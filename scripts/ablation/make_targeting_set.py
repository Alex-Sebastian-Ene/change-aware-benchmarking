"""Set aside the MMLU-Pro questions used to pick which units to zero.

A fixed random 15% of each subject's test questions, written to
configs/ablation/mmlu_pro_targeting.csv. Scoring and the dose pilot use only these;
analyses of change must leave them out, or the damage would be aimed at exactly the
questions that measure it. Run once and commit the table; rerunning gives the same rows.

    uv run --group matrix python scripts/ablation/make_targeting_set.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cabench.ablation_scoring import load_mmlu_pro

OUT = Path("configs/ablation/mmlu_pro_targeting.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--share", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()

    docs = load_mmlu_pro("test")[["question_id", "category"]]
    rng = np.random.default_rng(a.seed)
    parts = [d.iloc[rng.choice(len(d), size=round(a.share * len(d)), replace=False)]
             for _, d in docs.groupby("category")]  # categories in sorted order
    picked = pd.concat(parts).sort_values("question_id")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(a.out, index=False)
    counts = picked.category.value_counts().sort_index()
    print(counts.to_string())
    print(f"{len(picked)} of {len(docs)} questions -> {a.out}")


if __name__ == "__main__":
    main()
