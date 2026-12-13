"""The Liu et al. allocation for the flip strata and the Zhang, Dorner & Hardt 2025 baselines,
in one fold pass.

Uniform `random + paired` and `random + corrected parent model` are recomputed exactly as in
run_pairs.evaluate_pair (same orders) to check against *_intervals. Next to them:

- Liu et al. 2026 allocation for the flip strata: a_h ~ W_h (sqrt(p_h (1 - p_h)) + 0.75), at
  least 2 per stratum; same maps, within-stratum draws, estimators and guards as run_flip_strata.py.
- `random + ridge (Zhang)`: RidgeCV() (sklearn defaults) across all training-fold models, features
  their answers on the k sampled questions, target their full score; the child's predicted full
  score minus the parent's. Interval: run_pairs.conformal_intervals, as for V-optimal.
- `random + AIPW (Zhang)`: Ridge(alpha=10) per child, one row per sampled question, features the
  training-fold models' answers on it, label the child's answer; estimate = sampled mean
  + (N - k)/N * (mean prediction on unsampled - mean prediction on sampled) - parent's full
  score. Not cross-fitted, as in the paper; interval change_interval on the in-sample residuals.
- `random + AIPW (Zhang), cross-fitted`: halves as in corrected_change, change_interval on held-out
  residuals.
- `+ parent`: the parent's answer to the question as one more feature.

Inputs: as run_flip_strata.py (the answer matrix, pairs, folds and flip maps).
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_flips2/` (uniform + Liu) and `..._zhang_v3/`
(uniform + Zhang), each with `pairs.csv`, `predictions.csv`, `heldout_losses.csv` and
`summary.csv`; `--smoke` adds `_smoke` to both names. `..._zhang/` has the same
predictions with one mean per model in the ridge's conformal pool; rebuild_zhang.py makes
`_zhang_v2/` (per-row pool) and `_zhang_v3/` (model-weighted pool) from it without a refit.
Overrides: `run_pairs.evaluate_pair` is replaced by this module's `evaluate_pair`; the ridge's
interval is `run_pairs.conformal_intervals(records, method=RIDGE)`.

The full test-bed run took about 1.5 h with BLAS capped at 3 threads (OMP_NUM_THREADS,
MKL_NUM_THREADS and OPENBLAS_NUM_THREADS); without a cap the threads oversubscribed. The thread
count changes the IRT fit, and with it `random + corrected parent model`, by up to about 1e-3.

    uv run --group irt python scripts/irt/pairs/run_liu_zhang.py extended|ownruns|testbed [--smoke]
"""

import numpy as np
import pandas as pd
import run_flip_strata as fp  # builds pairs, folds and maps; puts scripts/irt on the path
from run_experiment import KS, SEEDS
from sklearn.linear_model import RidgeCV

from cabench.pairs import change_interval

rp, op = fp.rp, fp.op
LIU = ", Liu allocation"
RIDGE = "random + ridge (Zhang)"
AIPW, AIPW_X = "random + AIPW (Zhang)", "random + AIPW (Zhang), cross-fitted"
AIPW_P, AIPW_PX = "random + AIPW (Zhang) + parent", "random + AIPW (Zhang) + parent, cross-fitted"
ZHANG = [RIDGE, AIPW, AIPW_X, AIPW_P, AIPW_PX]
ALPHA_AIPW = 10.0
_train = {}


def training(pair_id):
    """Training-fold models of this pair's fold: (answers M x N float64, full scores M, items x
    models)."""
    f = fp.FOLD_OF[fp.PAIRS.loc[pair_id].root]
    if f not in _train:
        X = fp.Y[~np.isin(fp.ROOTS, fp.FOLDS[f])].astype(np.float64)
        _train.clear()
        _train[f] = (X, X.mean(1), np.ascontiguousarray(X.T))
    return _train[f]


def ridge_dual(F, y, alpha):
    """sklearn Ridge(alpha, fit_intercept=True) solved in the dual (k rows << features): coef,
    intercept."""
    mean_f, mean_y = F.mean(0), y.mean()
    Fc = F - mean_f
    a = np.linalg.solve(Fc @ Fc.T + alpha * np.eye(len(F)), y - mean_y)
    coef = Fc.T @ a
    return coef, mean_y - mean_f @ coef


def aipw_predict(XT, y_parent, fit, y_child, with_parent):
    """Ridge(alpha=10) on the `fit` questions; predictions for every question."""
    F = XT[fit]
    if with_parent:
        F = np.hstack([F, y_parent[fit, None]])
    coef, intercept = ridge_dual(F, y_child[fit], ALPHA_AIPW)
    pred = XT @ coef[: XT.shape[1]] + intercept
    if with_parent:
        pred = pred + y_parent * coef[-1]
    return pred


_checked = []


def check_against_sklearn(XT, y_parent, fit, y_child, with_parent, pred):
    """Once per run and variant: the dual solution equals sklearn's Ridge(alpha=10)."""
    from sklearn.linear_model import Ridge

    F = XT[fit] if not with_parent else np.hstack([XT[fit], y_parent[fit, None]])
    G = XT if not with_parent else np.hstack([XT, y_parent[:, None]])
    ref = Ridge(alpha=ALPHA_AIPW).fit(F, y_child[fit]).predict(G)
    gap = np.abs(ref - pred).max()
    print(
        f"  AIPW ridge vs sklearn Ridge(alpha=10), parent feature {with_parent}, k={len(fit)}: max "
        f"|diff| {gap:.1e}",
        flush=True,
    )
    assert gap < 1e-8
    _checked.append(with_parent)


def aipw_faithful(XT, y_parent, chosen, y_child, n_items, with_parent):
    pred = aipw_predict(XT, y_parent, chosen, y_child, with_parent)
    if with_parent not in _checked and len(chosen) >= 50:
        check_against_sklearn(XT, y_parent, chosen, y_child, with_parent, pred)
    unsampled = np.ones(n_items, bool)
    unsampled[chosen] = False
    k = len(chosen)
    estimate = y_child[chosen].mean() + (n_items - k) / n_items * (
        pred[unsampled].mean() - pred[chosen].mean()
    )
    return estimate - y_parent.mean(), y_child[chosen] - pred[chosen]


def aipw_crossfit(XT, y_parent, chosen, y_child, with_parent):
    halves = chosen[::2], chosen[1::2]
    estimate, residuals = 0.0, []
    for fit, held in (halves, halves[::-1]):
        pred = aipw_predict(XT, y_parent, fit, y_child, with_parent)
        r = y_child[held] - pred[held]
        estimate += len(held) / len(chosen) * (pred.mean() + r.mean())
        residuals.append(r)
    return estimate - y_parent.mean(), np.concatenate(residuals)


def liu_allocation(W, ph):
    a = W * (np.sqrt(ph * (1 - ph)) + 0.75)
    return a / a.sum()


def evaluate_pair(problem, pair_id, prior, ks, seeds):
    """run_flip_strata's rows with the Liu allocation, and the Zhang baselines on each uniform
    draw."""
    n_items = len(problem["X"])
    y_child, y_parent = problem["y_child"], problem["y_parent"]
    X, full, XT = training(pair_id)

    def zhang(chosen):
        model = RidgeCV().fit(X[:, chosen], full)
        ridge = model.predict(y_child[None, chosen])[0] - y_parent.mean()
        rows = [(RIDGE, ridge, {"ridge_alpha": model.alpha_})]
        for method, with_parent in ((AIPW, False), (AIPW_P, True)):
            change, residuals = aipw_faithful(XT, y_parent, chosen, y_child, n_items, with_parent)
            interval = change_interval(change, residuals, n_items)
            rows.append((method, change, {**interval, "residuals": "in-sample"}))
        for method, with_parent in ((AIPW_X, False), (AIPW_PX, True)):
            change, residuals = aipw_crossfit(XT, y_parent, chosen, y_child, with_parent)
            interval = change_interval(change, residuals, n_items)
            rows.append((method, change, {**interval, "residuals": "cross-fitted"}))
        return rows

    return fp.evaluate_pair(problem, pair_id, prior, ks, seeds, zhang, liu_allocation, LIU)


rp.evaluate_pair = evaluate_pair


def main():
    print(f"{len(fp.PAIRS)} pairs; {fp.Y.shape[1]} items; {fp.Y.shape[0]} models", flush=True)
    folds, pairs, ks, seeds, fit_kwargs = fp.FOLDS, fp.PAIRS, KS, SEEDS, {}
    tag = ""
    if op.SMOKE:
        pairs = fp.PAIRS.groupby("kind").head(2)
        folds = [f for f in fp.FOLDS if pairs.root.isin(f).any()][:2]
        pairs = pairs[pairs.root.isin(np.concatenate(folds))]
        ks, seeds, fit_kwargs, tag = [10, 50, 100], range(2), {"epochs": 100}, "_smoke"
    records, losses = rp.run_folds(
        fp.Y,
        fp.NAMES,
        pairs,
        fp.ROOTS,
        pd.factorize(fp.ITEMS.subject)[0],
        rp.N_DIMS,
        ks,
        seeds,
        folds,
        **fit_kwargs,
    )
    records = rp.conformal_intervals(records, method=RIDGE)
    uni = records.method.isin([rp.PAIRED, rp.CORRECTED])
    liu = records[uni | records.method.str.contains(LIU, regex=False)].reset_index(drop=True)
    fp.save(liu, losses, op.run_folder(op.MODE, f"_flips2{tag}"), "all")
    zhang = records[uni | records.method.isin(ZHANG)].reset_index(drop=True)
    fp.save(zhang, losses, op.run_folder(op.MODE, f"_zhang_v3{tag}"), "all")


if __name__ == "__main__":
    main()
