"""The V-optimal MIRT systems that the capability tracker grew out of, on the tracker's own runs.

- original: adaptive V-optimal MIRT (cabench.design.adaptive_design). Questions are chosen one at a
  time from the checkpoint's own answers. It starts from the average model and not from the base.
- original + base: a V-optimal panel chosen from the base (cabench.pairs.parent_design) and the
  parent-conditioned MIRT, without random questions, correction or look back.

Both get the tracker's item parameters and aim for the same targets. Neither has anything random
in it, so there is one seed.

Run: uv run --group irt --group matrix python scripts/irt/original.py <source> [k]
Sources are tracker.py's; writes results/irt/tracker/<source>_original.parquet.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pro_data import OUT
from scipy.special import expit
from tracker import THREADS, folds_of, prepare

from cabench.design import adaptive_design, parameter_context
from cabench.pairs import parent_design, posterior
from cabench.track import learn_prior_both_ways, run_problem

CHUNK = 32  # checkpoints chosen for at once, which limits the memory


def adaptive_answers(fold, checkpoints, weight, k):
    """Every checkpoint's expected answer on every question, from k questions of its own."""
    ctx = fold["context"]
    alpha, beta = ctx["alpha"].astype(float), ctx["beta"].astype(float)
    ctx = parameter_context(
        ctx["theta"].astype(float), alpha, beta, target=(alpha.T * weight) @ alpha / weight.sum()
    )

    def one(rows):
        Y = fold["Y"][rows].astype(float)
        _, items, theta = next(iter(adaptive_design(Y, ctx, [k])))
        filled = expit(theta @ alpha.T - beta)
        np.put_along_axis(filled, items, np.take_along_axis(Y, items, 1), 1)
        return filled.astype(np.float32)

    with ThreadPoolExecutor(THREADS) as threads:
        parts = [checkpoints[i : i + CHUNK] for i in range(0, len(checkpoints), CHUNK)]
        return np.vstack(list(threads.map(one, parts)))


def panel_answers(fold, codes, runs, k):
    """The same from a panel chosen with the base's answers and the parent-conditioned MIRT."""
    Y, index, train = fold["Y"], {n: i for i, n in enumerate(fold["names"])}, fold["train"]
    models = sorted({*train.parent, *train.child, *(base for _, _, base, _ in runs)})
    with ThreadPoolExecutor(THREADS) as threads:
        made = threads.map(lambda m: run_problem(Y[index[m]], fold["context"], codes), models)
        problems = dict(zip(models, made, strict=True))
    pairs = [(Y[index[p.parent]], Y[index[p.child]], problems[p.parent], problems[p.child])
             for p in train.itertuples()]  # fmt: skip
    prior = learn_prior_both_ways(pairs)
    shifts = np.array([c["theta_parent"] - p["theta_parent"] for _, _, p, c in pairs])
    panels, filled = {}, []
    for _, _, base, checkpoints in runs:
        problem = problems[base]
        if base not in panels:
            panels[base] = parent_design(problem, shifts, k, True, 0.0)
        for c in checkpoints:
            y = Y[index[c]].astype(float)
            answers = posterior(problem, panels[base], prior, problem["n_base"], y[panels[base]])[2]
            answers[panels[base]] = y[panels[base]]
            filled.append(answers.astype(np.float32))
    return np.array(filled)


def original(fold, k):
    """One row per system, checkpoint and target: estimated and true change from the base."""
    codes, targets = prepare(fold)
    Y, index, runs = fold["Y"], {n: i for i, n in enumerate(fold["names"])}, fold["runs"]
    cases = pd.DataFrame(
        [(run, str(lineage), base, t, c) for run, lineage, base, steps in runs
         for t, c in enumerate(steps)], columns=["run", "lineage", "base", "step", "checkpoint"],
    )  # fmt: skip
    child, base = (np.array([index[m] for m in cases[c]]) for c in ("checkpoint", "base"))
    systems = {"original": adaptive_answers(fold, child, targets["overall"], k),
               "original + base": panel_answers(fold, codes, runs, k)}  # fmt: skip
    rows = []
    for target, weight in targets.items():
        w = (weight / weight.sum()).astype(np.float32)
        start, truth = Y[base] @ w, Y[child] @ w
        for system, filled in systems.items():
            change = {"change": filled @ w - start, "true_change": truth - start}
            rows.append(cases.assign(target=target, system=system, parent_score=start, **change))
    return pd.concat(rows, ignore_index=True).assign(k=k, seed=0)


def main():
    source, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    parts = []
    for number, fold in enumerate(folds_of(source)):
        rows = original(fold, k).assign(fold=number)
        parts.append(rows)
        overall = rows[rows.target == "overall"]
        error = (overall.change - overall.true_change).abs().groupby(overall.system).mean() * 100
        print(f"{source} {number}: {error.round(2).to_dict()}", flush=True)
    pd.concat(parts).to_parquet(OUT / f"{source}_original.parquet", index=False)


if __name__ == "__main__":
    main()
