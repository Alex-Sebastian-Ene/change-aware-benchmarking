"""The tracker's stages (tracker.py) on questions chosen by MBAT instead of its panel.

MBAT is the pair study's (scripts/irt/pairs/run_intervals.py): the fold's 3-D MIRT with its items
frozen, a Gaussian prior on the checkpoint's ability centred on its parent's, with the second
moment of the training pairs' ability shifts as its covariance, and every next question the
V-optimal one under the posterior so far (cabench.design.adaptive_design). Each checkpoint is
asked on its own, k questions chosen from its own answers.

What the tracker's stages then see, for training pairs and test runs alike, so the correction
learns from rows made the same way:
- `estimate` and `se` are MBAT's: its posterior fill-in of the unasked questions and the
  Laplace standard error of each target's change;
- there is no random question, so no unbiased check: `unbiased` is MBAT's estimate with a
  standard error of 100 points, which gives it no weight in `change` or in the look-back;
- `pairs_estimate` is the tracker's own posterior (cabench.pairs) on the same questions, for
  comparison only;
- the bank regression and the learned correction read the asked questions as they are.

paired=1 makes MBAT's change paired: on the unasked questions it is MBAT's prediction for the
checkpoint minus its prediction for the parent (at the parent's ability), not minus the
parent's actual answers, so the parent's own misfit to the item model cancels. The unasked
part's noise is then the observed flip share per question, not p (1 - p).

Run: python scripts/irt/tracker_mbat.py <source> [tracker.py options] [paired=1]
The rows go to results/irt/tracker/<name>.parquet and <name>_past.parquet, as tracker.py's do.
"""

import hashlib
import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pro_data
import tracker
from scipy.special import expit

from cabench.design import adaptive_design, model_context, voptimal_gain
from cabench.pairs import posterior
from cabench.regression import add_regression

OPTIONS = {"ks": "100,200", **dict(a.split("=") for a in sys.argv[2:])}
K_LIST = sorted(int(k) for k in OPTIONS["ks"].split(","))
K_MAX = K_LIST[-1]
CHUNK = 128  # checkpoints chosen for at once
WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
NO_CHECK = 1.0  # the standard error given to the missing unbiased estimate: 100 points
EMPTY = np.zeros(0, dtype=int)
LOCK = threading.Lock()
PAIRED = OPTIONS.get("paired", "0") == "1"


def digest(x):
    data = np.ascontiguousarray(x, dtype=np.float32).tobytes()
    return hashlib.blake2b(data, digest_size=16).digest()


def map_theta(responses, items, alpha, beta, mu, precision, initial=None):
    """run_intervals.map_theta with one prior mean per model (mu is (models, D) or (D,))."""
    responses = np.asarray(responses, dtype=float)
    a = np.broadcast_to(alpha[items], (*responses.shape, alpha.shape[1]))
    b = np.broadcast_to(beta[items], responses.shape)
    mu = np.broadcast_to(mu, (len(responses), alpha.shape[1]))
    theta = mu.copy() if initial is None else np.array(initial, dtype=float)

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


def gain_of(alpha, weights, covariance, target):
    """cabench.design.voptimal_gain for many models at once, with batched matrix products."""
    c = covariance @ alpha.T  # models x D x Q
    numerator = weights * (c * (target @ c)).sum(1)
    return numerator / (1 + weights * (alpha.T[None] * c).sum(1))


def choose(answers, mu, alpha, beta, precision, target, n=K_MAX):
    """(questions, {k: ability}) of MBAT for every row of answers, n questions each."""
    m = len(answers)
    available = np.isfinite(answers)
    chosen, responses = np.empty((m, n), dtype=int), np.empty((m, n))
    theta, rows, thetas = mu.copy(), np.arange(m), {}
    for t in range(n):
        p = expit(theta @ alpha.T - beta)
        w = p * (1 - p)
        a = alpha[chosen[:, :t]]
        info = precision + np.einsum(
            "mkd,mk,mke->mde", a, np.take_along_axis(w, chosen[:, :t], 1), a
        )
        gain = gain_of(alpha, w, np.linalg.inv(info), target)
        gain[~available] = -np.inf
        item = gain.argmax(1)
        chosen[:, t], responses[:, t] = item, answers[rows, item]
        available[rows, item] = False
        theta = map_theta(
            responses[:, : t + 1], chosen[:, : t + 1], alpha, beta, mu, precision, theta
        )
        if t + 1 in K_LIST:
            thetas[t + 1] = theta.copy()
    return chosen, thetas


def shift_prior(fold):
    """MBAT's prior from the fold's training pairs: ability shifts' second moment and precision."""
    ctx, Y, train = fold["context"], fold["Y"], fold["train"]
    index = {n: i for i, n in enumerate(fold["names"])}
    models = sorted(set(train.parent) | set(train.child))
    theta = dict(zip(models, abilities(ctx, Y[[index[m] for m in models]]), strict=True))
    s = np.array([theta[p.child] - theta[p.parent] for p in train.itertuples()])
    moment = s.T @ s / len(s)
    moment += np.eye(len(moment)) * max(np.trace(moment) / len(moment), 1e-3) * 1e-3
    sd = np.sqrt(np.diag(moment)).round(3)
    print(f"  MBAT prior from {len(s)} training pairs: shift SD {sd}")
    target = ctx["alpha"].T @ ctx["alpha"] / len(ctx["alpha"])
    return {"moment": moment, "precision": np.linalg.inv(moment), "target": target}


def abilities(ctx, answers):
    """Each row's ability from all its answers, under the population prior (as MBAT's parent)."""
    answers = np.asarray(answers, dtype=float)
    assert np.isfinite(answers).all(), "a base or training model has unanswered questions"
    every = np.arange(answers.shape[1])
    return np.vstack(
        [ctx["infer"](answers[i : i + CHUNK], every) for i in range(0, len(answers), CHUNK)]
    )


def fill(fold, pairs, parallel=True):
    """Choose MBAT's questions for every (base answers, checkpoint answers) not yet chosen for.

    parallel spreads the checkpoints over WORKERS forked processes; only call it so while no
    other thread is running."""
    cache, ctx, mbat = fold["_mbat"], fold["context"], fold["mbat"]
    todo = {}
    for y_base, y in pairs:
        key = digest(y_base), digest(y)
        if key not in cache:
            todo[key] = y_base, y
    if not todo:
        return
    start, keys = time.time(), list(todo)
    bases = {k[0]: todo[k][0] for k in keys}
    parent = dict(zip(bases, abilities(ctx, list(bases.values())), strict=True))
    workers = WORKERS if parallel else 1
    size = max(1, min(CHUNK, -(-len(keys) // workers)))
    parts = [keys[i : i + size] for i in range(0, len(keys), size)]
    fixed = ctx["alpha"], ctx["beta"], mbat["precision"], mbat["target"]
    jobs = [
        (np.array([todo[k][1] for k in part], dtype=float), np.array([parent[k[0]] for k in part]))
        for part in parts
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            results = list(
                pool.map(choose, *zip(*jobs, strict=True), *([f] * len(jobs) for f in fixed))
            )
    else:
        results = [choose(answers, mu, *fixed) for answers, mu in jobs]
    for part, (chosen, thetas) in zip(parts, results, strict=True):
        for j, key in enumerate(part):
            cache[key] = chosen[j], {k: v[j] for k, v in thetas.items()}
    took = time.time() - start
    print(
        f"  MBAT chose for {len(keys)} checkpoints in {took:.0f} s ({workers} processes)",
        flush=True,
    )


def check(fold):
    """choose() picks what cabench.design.adaptive_design picks, for one training pair."""
    ctx, mbat, Y = fold["context"], fold["mbat"], fold["Y"]
    index = {n: i for i, n in enumerate(fold["names"])}
    pair = next(fold["train"].itertuples())
    y_p, y_c = Y[index[pair.parent]].astype(float), Y[index[pair.child]].astype(float)
    mu = abilities(ctx, y_p[None])[0]
    alpha, beta, precision = ctx["alpha"], ctx["beta"], mbat["precision"]

    def infer(responses, items, initial=None):
        return map_theta(responses, items, alpha, beta, mu, precision, initial)

    mctx = model_context(mu[None], alpha, ctx["predict"], infer, prior_cov=mbat["moment"])
    n = min(30, K_MAX)
    theirs = next(i for k, i, _ in adaptive_design(y_c[None], mctx, [n], "voptimal"))[0]
    mine = choose(y_c[None], mu[None], alpha, beta, precision, mbat["target"], n)[0][0]
    w = np.random.default_rng(0).random((2, len(alpha)))
    cov = np.linalg.inv(np.stack([precision, 2 * precision]))
    assert np.allclose(
        gain_of(alpha, w, cov, mbat["target"]), voptimal_gain(alpha, w, cov, mbat["target"])
    )
    assert (mine == theirs).all(), (mine, theirs)
    print(f"  check: the first {n} questions match cabench.design.adaptive_design", flush=True)


def parent_ability(fold, y_base):
    """MBAT's prior mean for a base: its ability from all its answers, once per fold."""
    key = digest(y_base)
    known = fold.setdefault("_parent", {})
    if key not in known:
        known[key] = abilities(fold["context"], y_base[None])[0]
    return known[key]


def parent_prediction(fold, y_base):
    """MBAT's P(correct) for the base on every question, at the base's ability."""
    ctx = fold["context"]
    return expit(ctx["alpha"] @ parent_ability(fold, y_base) - ctx["beta"])


def mbat_rows(fold, problem, prior, y_base, answers, chosen, thetas, targets):
    """checkpoint_rows' columns from MBAT's questions and posterior (paired if PAIRED)."""
    ctx, precision = fold["context"], fold["mbat"]["precision"]
    alpha, beta = ctx["alpha"], ctx["beta"]
    p_parent = parent_prediction(fold, y_base) if PAIRED else None
    names = list(targets)
    W = np.array([w / w.sum() for w in targets.values()])
    rows = []
    for t, (items, theta) in enumerate(zip(chosen, thetas, strict=True)):
        y = np.full(len(y_base), np.nan)
        y[items] = answers[t][items]
        p = expit(alpha @ theta - beta)
        v = p * (1 - p)
        covariance = np.linalg.inv(precision + (alpha[items] * v[items, None]).T @ alpha[items])
        unseen = np.isnan(y)
        if PAIRED:
            estimate = W @ np.where(unseen, p - p_parent, y - y_base)
            noise = np.where(unseen, np.mean(y[items] != y_base[items]), 0.0)
        else:
            estimate = W @ (np.where(unseen, p, y) - y_base)
            noise = unseen * v
        slope = (W * (unseen * v)) @ alpha
        se = np.sqrt(np.einsum("td,de,te->t", slope, covariance, slope) + (W**2 * noise).sum(1))
        p10 = posterior(problem, items, prior, problem["n_base"], y[items])[2]
        theirs = W @ (np.where(unseen, p10, y) - y_base)
        for j, target in enumerate(names):
            asked = items[targets[target][items] > 0]
            wrong, right = asked[y_base[asked] == 0], asked[y_base[asked] == 1]
            rows.append({
                "step": t, "target": target, "estimate": estimate[j], "se": se[j],
                "unbiased": estimate[j], "unbiased_se": NO_CHECK,
                "asked_change": (y - y_base)[asked].mean() if len(asked) else 0.0,
                "learned_rate": y[wrong].mean() if len(wrong) else 0.0,
                "forgot_rate": 1 - y[right].mean() if len(right) else 0.0,
                "parent_score": W[j] @ y_base, "pairs_estimate": theirs[j],
            })  # fmt: skip
    return pd.DataFrame(rows)


def estimated(fold, prior, codes, targets, y_base, answers, k, rng, bank, problem=None):
    """tracker.estimated with MBAT's questions and estimate."""
    y_base, answers = np.asarray(y_base, dtype=float), np.asarray(answers, dtype=float)
    keys = [(digest(y_base), digest(y)) for y in answers]
    if any(key not in fold["_mbat"] for key in keys):
        with LOCK:
            print("  MBAT: choosing for a checkpoint that was not prepared", flush=True)
            fill(fold, [(y_base, y) for y in answers], parallel=False)
    paths = [fold["_mbat"][key] for key in keys]
    chosen = [path[0][:k] for path in paths]
    thetas = [path[1][k] for path in paths]
    rows = mbat_rows(fold, problem, prior, y_base, answers, chosen, thetas, targets)
    rows = add_regression(rows, bank, y_base, answers, EMPTY, chosen, targets)
    return rows, EMPTY, chosen


_learn, _follow = tracker.learn, tracker.follow


def learn(fold, ks, seed=0):
    """tracker.learn, after MBAT's prior and its questions for every training pair."""
    assert not fold.get("base") and fold.get("irt", True), "MBAT replaces the IRT design"
    assert set(ks) <= set(K_LIST)
    fold["mbat"], fold["_mbat"] = shift_prior(fold), {}
    check(fold)
    Y, index = fold["Y"], {n: i for i, n in enumerate(fold["names"])}
    pairs = [
        (Y[index[a]], Y[index[b]])
        for p in fold["train"].itertuples()
        for a, b in ((p.parent, p.child), (p.child, p.parent))
    ]
    fill(fold, pairs)
    return _learn(fold, ks, seed)


def follow(fold, learned, ks, seeds):
    """tracker.follow, after MBAT's questions for every test checkpoint."""
    Y, index = fold["Y"], {n: i for i, n in enumerate(fold["names"])}
    public = pro_data.PUBLIC if fold.get("public") else {}
    pairs = [
        (Y[index[public.get(base, base)]], Y[index[c]])
        for _, _, base, checkpoints in fold["runs"]
        for c in checkpoints
    ]
    fill(fold, pairs)
    return _follow(fold, learned, ks, seeds)


if __name__ == "__main__":
    tracker.estimated, tracker.learn, tracker.follow = estimated, learn, follow
    tracker.main()
