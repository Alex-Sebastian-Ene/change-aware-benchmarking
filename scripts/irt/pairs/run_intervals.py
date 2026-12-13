"""Interval methods for the parent/child pair protocol.

The five protocol methods come from run_pairs.evaluate_pair. New rows are appended per
pair, and the steps that need other folds (conformal, MBAT's regression, drift) run after all
folds, next to the existing conformal step. Data, pairs and folds come from run_own_pairs.build,
as in efficbench_pairs.py (extended) and run_own_pairs.py (ownruns, testbed), so the folds match.

Inputs: as efficbench_pairs.py (extended) or run_own_pairs.py (ownruns, testbed).
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_intervals/` (`run_pairs.run`'s files);
`--smoke` writes `..._intervals_smoke/`.
Overrides: `run_pairs.learn_prior`, `run_pairs.evaluate_pair` and `run_pairs.conformal_intervals`
are replaced by this module's versions, which compute the protocol methods unchanged and add
the new ones. run_intervals_round2.py imports this module with these overrides in place. `main`
also wraps `run_pairs.fit_context` and `run_pairs.evaluate_pair` to print timings
(`run_own_pairs.timing`).

    uv run --group irt python scripts/irt/pairs/run_intervals.py extended|ownruns|testbed [--smoke]
"""

import numpy as np
import pandas as pd
import run_own_pairs as op  # reads the mode from argv; puts scripts/irt on the path
import run_pairs as rp
from scipy.special import expit
from scipy.stats import norm

from cabench.design import adaptive_design, model_context
from cabench.intervals import (
    audit,
    conformal_quantile,
    drift_interval,
    paired_estimates,
    score_sd,
)
from cabench.pairs import LEVELS

DELTA = 0.01
AUDITS = (25, 50)
DRIFT_A, MIN_GROUP = 25, 4  # drift uses the 25-question audits; a group needs 4 tested pairs
SCALED = "V-optimal + scaled conformal"
MBAT, MBAT_RAW = "MBAT", "MBAT, no regression"
AUDIT = {a: f"V-optimal + audit {a}" for a in AUDITS}
DRIFT = f"V-optimal + drift {DRIFT_A}"
PEST = "random + paired estimates"
RIDGE = 1e-3


# ---------------------------------------------------------------- MBAT prior per fold
class Prior(tuple):
    """learn_prior's (mean, precision), plus the second moment of training theta shifts."""

    shift_moment = None


_learn_prior = rp.learn_prior


def learn_prior(problems):
    prior = Prior(_learn_prior(problems))
    shifts = []
    for p in problems:
        every = np.arange(len(p["y_parent"]))
        theta_parent = p["ctx"]["infer"](p["y_parent"][None], every)[0]
        theta_child = p["ctx"]["infer"](p["y_child"][None], every)[0]
        shifts.append(theta_child - theta_parent)
    s = np.array(shifts)
    moment = s.T @ s / len(s)
    prior.shift_moment = (
        moment + np.eye(len(moment)) * max(np.trace(moment) / len(moment), 1e-3) * 1e-3
    )
    print(
        f"  MBAT prior from {len(s)} training pairs: shift SD per dimension "
        f"{np.sqrt(np.diag(moment)).round(3)}",
        flush=True,
    )
    return prior


def map_theta(responses, items, alpha, beta, mu, precision, initial=None):
    """cabench.design.infer_theta with an explicit Gaussian prior (mean mu, given precision)."""
    responses = np.asarray(responses, dtype=float)
    a = np.broadcast_to(alpha[items], (*responses.shape, alpha.shape[1]))
    b = np.broadcast_to(beta[items], responses.shape)
    theta = np.broadcast_to(mu, (len(responses), len(mu))).copy()
    if initial is not None:
        theta[:] = initial

    def objective(t):
        z = np.einsum("mkd,md->mk", a, t) - b
        d = t - mu
        return (np.logaddexp(0, z) - responses * z).sum(1) + 0.5 * np.sum(d @ precision * d, 1)

    for _ in range(50):
        p = expit(np.einsum("mkd,md->mk", a, theta) - b)
        grad = np.einsum("mkd,mk->md", a, p - responses) + (theta - mu) @ precision
        hessian = np.einsum("mkd,mk,mke->mde", a, p * (1 - p), a) + precision
        step = np.linalg.solve(hessian, grad[..., None])[..., 0]
        if np.max(np.abs(step), initial=0) < 1e-6:
            break
        scale = np.ones(len(theta))
        loss = objective(theta)
        for _ in range(25):
            candidate = theta - scale[:, None] * step
            bad = objective(candidate) > loss - 1e-4 * scale * np.sum(grad * step, 1)
            if not bad.any():
                break
            scale[bad] *= 0.5
        theta -= scale[:, None] * step
    return theta


# ---------------------------------------------------------------- new rows per pair
def new_rows(problem, pair_id, prior, ks, seeds):
    ctx = problem["ctx"]
    alpha, beta = ctx["alpha"], ctx["beta"]
    y_c, y_p = problem["y_child"], problem["y_parent"]
    n = len(y_c)
    every = np.arange(n)
    parent_score = y_p.mean()
    rows = []

    def add(method, k, seed, estimate, **extra):
        rows.append(
            {
                "method": method,
                "k": k,
                "seed": seed,
                "pred_score": estimate,
                "parent_score": parent_score,
                "n_items": n,
                **extra,
            }
        )

    def pirt(items, theta):
        p = expit(theta @ alpha.T - beta)
        return p, p.mean() + (y_c[items] - p[items]).sum() / n

    def sd_of(theta, items, cov):
        seen = np.zeros((1, n), dtype=bool)
        seen[0, items] = True
        return score_sd(theta[None], alpha, beta, seen, cov)[0]

    # V-optimal under the training prior, at every k and at every k - A
    audit_ks = {a: [k for k in ks if k > a] for a in AUDITS}
    v_ks = sorted(set(ks) | {k - a for a in AUDITS for k in audit_ks[a]})
    path = {k: (i[0], t[0]) for k, i, t in adaptive_design(y_c[None], ctx, v_ks, "voptimal")}

    # 1. V-optimal + scaled conformal (interval added after all folds)
    for k in ks:
        items, theta = path[k]
        _, score = pirt(items, theta)
        sd = sd_of(theta, items, ctx["prior_cov"])
        for seed in seeds:
            add(SCALED, k, seed, score - parent_score, scale=sd)

    # 2. MBAT: prior centred on the parent's theta, shift second moment from training pairs
    theta_parent = ctx["infer"](y_p[None], every)[0]
    moment = prior.shift_moment
    precision = np.linalg.inv(moment)

    def infer(responses, items, initial=None):
        return map_theta(responses, items, alpha, beta, theta_parent, precision, initial)

    mctx = model_context(theta_parent[None], alpha, ctx["predict"], infer, prior_cov=moment)
    for k, items, theta in adaptive_design(y_c[None], mctx, ks, "voptimal"):
        items, theta = items[0], theta[0]
        _, score = pirt(items, theta)
        sd = sd_of(theta, items, moment)
        flip = float(np.mean(y_c[items] != y_p[items]))
        for seed in seeds:
            for method in (MBAT_RAW, MBAT):
                add(method, k, seed, score - parent_score, scale=sd, flip_obs=flip)

    # 3. V-optimal on k - A items + A random audit questions among the unasked; 4. drift inputs
    for a in AUDITS:
        for k in ks:
            if k <= a:
                for seed in seeds:
                    add(AUDIT[a], k, seed, np.nan)
                    if a == DRIFT_A:
                        add(DRIFT, k, seed, np.nan)
                continue
            items, theta = path[k - a]
            p, score = pirt(items, theta)
            unasked = np.setdiff1d(every, items)
            share = len(unasked) / n
            sd = sd_of(theta, items, ctx["prior_cov"])
            for seed in seeds:
                draw = np.random.default_rng([seed, pair_id, a]).choice(unasked, a, replace=False)
                mean, var = audit((y_c[draw] - p[draw])[None], len(unasked))
                estimate = score + share * mean[0] - parent_score
                interval = {}
                for level in LEVELS:
                    half = norm.ppf(0.5 + level / 200) * share * np.sqrt(var[0])
                    interval[f"low_{level}"], interval[f"high_{level}"] = (
                        estimate - half,
                        estimate + half,
                    )
                add(AUDIT[a], k, seed, estimate, **interval)
                if a == DRIFT_A:
                    add(
                        DRIFT,
                        k,
                        seed,
                        np.nan,
                        raw_score=score,
                        scale=sd,
                        share=share,
                        audit_mean=mean[0],
                        audit_var=var[0],
                    )

    # 5. paired_estimates on the same random items as random + paired
    q = np.full(n, 1 / n)
    for seed in seeds:
        order = np.random.default_rng([seed, pair_id]).permutation(n)
        for k in ks:
            items = order[:k]
            answers = np.vstack([y_c[items], y_p[items]])
            row = {}
            for level in LEVELS:
                _, pair = paired_estimates(answers, items, q, level=level, tie_margin=DELTA)
                diff, se, decision = pair["diff"].iloc[0], pair.se.iloc[0], pair.decision.iloc[0]
                half = norm.ppf(0.5 + level / 200) * se
                row[f"low_{level}"], row[f"high_{level}"] = diff - half, diff + half
                row[f"decision_{level}"] = decision
            add(PEST, k, seed, diff, **row)
    return rows


_evaluate_pair = rp.evaluate_pair


def evaluate_pair(problem, pair_id, prior, ks, seeds):
    return _evaluate_pair(problem, pair_id, prior, ks, seeds) + new_rows(
        problem, pair_id, prior, ks, seeds
    )


# ---------------------------------------------------------------- steps that need other folds
def scaled_conformal(records, method):
    rows = records[records.method == method]
    score = (rows.pred_score - rows.true_score).abs() / rows.scale
    per_pair = score.groupby([rows.k, rows.split, rows.model_id, rows.parent]).mean()
    for (k, split), index in rows.groupby(["k", "split"]).groups.items():
        calibration = per_pair.loc[k].drop(split, level="split").to_numpy()
        for level in LEVELS:
            half = conformal_quantile(calibration, level) * records.loc[index, "scale"]
            records.loc[index, f"low_{level}"] = records.loc[index, "pred_score"] - half
            records.loc[index, f"high_{level}"] = records.loc[index, "pred_score"] + half
    return records


def mbat_features(df, kinds):
    """Intercept, parent score, observed flip share, and a dummy for each kind after the first."""
    dummies = [(df.kind == kind).to_numpy(float) for kind in kinds[1:]]
    return np.column_stack([np.ones(len(df)), df.parent_score, df.flip_obs, *dummies])


def mbat_fit(train, kinds):
    """Ridge coefficients of the error (estimate minus truth) on mbat_features."""
    X, y = mbat_features(train, kinds), (train.pred_score - train.true_score).to_numpy()
    return np.linalg.solve(X.T @ X + RIDGE * np.eye(X.shape[1]), X.T @ y)


def mbat_conformal(records, method, correction):
    """Subtract `correction` from `method`'s estimates; conformal intervals on what is left.

    correction(df, pool, leave_out) gives (shift per row of df, fallback per row or None), fitted
    on the pairs in `pool` outside the folds `leave_out`. Calibration residuals are cross-fitted
    (the fit leaves out the test and the calibration fold); the pool is every other-fold pair. A
    fallback goes to the `fallback` column of the test rows.
    """
    rows = records[records.method == method]
    unique = rows.drop_duplicates(["k", "split", "model_id", "parent"])
    splits = sorted(unique.split.unique())
    for k in sorted(unique.k.unique()):
        u = unique[unique.k == k]
        for f in splits:
            scores = []
            for g in splits:
                if g != f:
                    calibration = u[u.split == g]
                    shift, _ = correction(calibration, u, {f, g})
                    residual = calibration.pred_score - shift - calibration.true_score
                    scores.append((residual.abs() / calibration.scale).to_numpy())
            scores = np.concatenate(scores)
            index = rows.index[(rows.k == k) & (rows.split == f)]
            test = records.loc[index]
            shift, fallback = correction(test, u, {f})
            corrected = test.pred_score - shift
            records.loc[index, "pred_score"] = corrected
            if fallback is not None:
                records.loc[index, "fallback"] = fallback
            for level in LEVELS:
                half = conformal_quantile(scores, level) * test.scale
                records.loc[index, f"low_{level}"] = corrected - half
                records.loc[index, f"high_{level}"] = corrected + half
    return records


def mbat_regression(records):
    """Correct MBAT by a ridge fit of its error on test-time features; conformal on the rest."""
    kinds = sorted(records.kind.unique())

    def correction(df, pool, leave_out):
        train = pool[~pool.split.isin(leave_out)]
        b = mbat_fit(train, kinds) if len(train) else np.zeros(2 + len(kinds))
        return mbat_features(df, kinds) @ b, None

    return mbat_conformal(records, MBAT, correction)


def drift(
    records, method=DRIFT, keys=("split", "root"), label="drift", groups="held-out lineage groups"
):
    """Drift intervals for `method`, each pair helped by the other pairs of its group (`keys`,
    split first) and seed, in groups with at least MIN_GROUP tested pairs."""
    keys = list(keys)
    rows = records[(records.method == method) & records.raw_score.notna()]
    true_residual = (rows.parent_score + rows.true_score - rows.raw_score) / rows.share
    per_pair = true_residual.groupby([rows.k, rows.split, rows.model_id, rows.parent]).mean()
    sizes = rows.drop_duplicates([*keys, "model_id", "parent"]).groupby(keys).size()
    qualified = sizes[sizes >= MIN_GROUP]
    print(
        f"{label}: {len(qualified)} of {len(sizes)} {groups} have >= {MIN_GROUP} "
        f"tested pairs ({qualified.sum()} pairs)",
        flush=True,
    )
    results = {}
    for (k, split, *group, _seed), g in rows.groupby(["k", *keys, "seed"]):
        if (split, *group) not in qualified.index:
            continue
        floor = per_pair.loc[k].drop(split, level="split").var(ddof=1)
        means, variances = g.audit_mean.to_numpy(), g.audit_var.to_numpy()
        for position, j in enumerate(g.index):
            helpers = np.arange(len(g)) != position
            row = g.loc[j]
            out = {}
            for level in LEVELS:
                estimate, low, high = drift_interval(
                    row.raw_score,
                    row.scale,
                    row.share,
                    means[helpers],
                    variances[helpers],
                    floor,
                    level,
                )
                out["pred_score"] = estimate - row.parent_score
                out[f"low_{level}"], out[f"high_{level}"] = (
                    low - row.parent_score,
                    high - row.parent_score,
                )
            results[j] = out
    if results:
        filled = pd.DataFrame.from_dict(results, orient="index")
        records.loc[filled.index, filled.columns] = filled
    return records


_conformal_intervals = rp.conformal_intervals


def conformal_intervals(records):
    records = _conformal_intervals(records)
    for method in (SCALED, MBAT_RAW):
        records = scaled_conformal(records, method)
    records = mbat_regression(records)
    records = drift(records)
    records["signed_error"] = records.pred_score - records.true_score
    records["abs_error"] = records.signed_error.abs()
    return records


rp.learn_prior, rp.evaluate_pair, rp.conformal_intervals = (
    learn_prior,
    evaluate_pair,
    conformal_intervals,
)


def main(suffix="_intervals"):
    Y, names, items, pairs, roots, _ = op.build()
    print(f"{len(pairs)} pairs in {pairs['root'].nunique()} separate lineage groups", flush=True)
    print(pairs.kind.value_counts().to_string(), flush=True)
    folds, ks, seeds, fit_kwargs, out = op.settings(pairs, suffix)
    op.timing()
    summary, _, checks = rp.run(
        Y,
        names,
        pairs,
        roots,
        pd.factorize(items.subject)[0],
        out,
        rp.N_DIMS,
        ks,
        seeds,
        folds,
        **fit_kwargs,
    )
    op.show(summary)
    print(checks)
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
