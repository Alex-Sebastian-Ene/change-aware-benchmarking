"""Why starting from the base helps: what both item response models expect of every question.

For the last checkpoint of every real fine-tune on MMLU-Pro, from 200 of its answers each:
- `mirt` is the V-optimal MIRT's chance that the checkpoint is right, from its own answers only,
- `ours` is the parent-conditioned MIRT's, which also knows how the base answered that question.

Writes results/irt/pro/questions.parquet: a row per run and question that neither has asked.

Run: uv run --group irt --group matrix python scripts/irt/pro_mechanism.py
"""

import numpy as np
import pandas as pd
from original import adaptive_answers
from pro_data import PRO_SUBJECTS
from pro_report import OUT
from tracker import folds_of, prepare

from cabench.pairs import posterior
from cabench.track import learn_prior_both_ways, questions, run_problem

K = 200


def main():
    fold = next(iter(folds_of("team_pro")))
    codes, targets = prepare(fold)
    chosen = {t: w for t, w in targets.items() if t in PRO_SUBJECTS or t == "overall"}
    Y, index, ctx = fold["Y"], {n: i for i, n in enumerate(fold["names"])}, fold["context"]
    train, problems = fold["train"], {}
    for m in sorted({*train.parent, *train.child}):
        problems[m] = run_problem(Y[index[m]], ctx, codes)
    prior = learn_prior_both_ways(
        [(Y[index[p.parent]], Y[index[p.child]], problems[p.parent], problems[p.child])
         for p in train.itertuples()]
    )  # fmt: skip
    runs = [r for r in fold["runs"] if "twin" not in r[0]]
    last = np.array([index[r[3][-1]] for r in runs])
    mirt, parts = adaptive_answers(fold, last, targets["overall"], K), []
    for (run, _, base, _), child, p in zip(runs, last, mirt, strict=True):
        y, y_base = Y[child], Y[index[base]]
        problem, rng = run_problem(y_base, ctx, codes), np.random.default_rng(0)
        panel, samples = questions(problem, prior, codes, chosen, K, 1, rng)
        asked = np.r_[panel, samples[0]]
        ours = posterior(problem, asked, prior, problem["n_base"], y[asked].astype(float))[2]
        new = ~np.isin(np.arange(len(y)), asked) & (p > 0) & (p < 1)
        part = {"right": y, "base_right": y_base, "mirt": p, "ours": ours, "subject": fold["area"]}
        parts.append(pd.DataFrame({n: v[new] for n, v in part.items()}).assign(run=run))
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(OUT / "questions.parquet", index=False)
    print(out.groupby(["run", "base_right"])[["right", "mirt", "ours"]].mean().round(3))
    for name in ("mirt", "ours"):
        guess = (out[name] > 0.5) == (out.right > 0.5)
        print(name, "single questions guessed right:", round(100 * guess.mean(), 1), "%",
              "squared error:", round(((out[name] - out.right) ** 2).mean(), 4))  # fmt: skip


if __name__ == "__main__":
    main()
