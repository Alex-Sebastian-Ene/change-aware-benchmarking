"""Choose the questions that show a fine-tune's change, and learn from past fine-tunes how the
estimate of it is wrong.

Owners: A. Vijaykrishnan, A. Chitnis.

change_panel picks the questions that shrink the variance of the change itself under the
parent-conditioned model (cabench.pairs). fit_correction learns from training pairs how the IRT
estimate is wrong, and combine weighs the corrected estimate against an unbiased one from random
questions (docs/mmlu-pro-results.md).
"""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from cabench.pairs import posterior
from cabench.regression import COLUMNS


def before_answers(problem, prior):
    """P(child right) on every item before the child answers anything."""
    return posterior(problem, np.array([], dtype=int), prior, problem["n_base"])[2]


def change_panel(problem, prior, k, targets, strata, power=0.5, scales=(1, 10), candidates=None):
    """k items that most reduce the variance of the estimated change, greedily and nested.

    targets is a list of item weights (the whole benchmark, a subject group, ...). The
    variance of each target's change is g' Cov(b) g with g = d(change)/db. It is averaged
    over the targets and over two priors, typical changes and ones `scales` times as
    variable, each relative to its value before any answer. Unlike parent_design, every
    coefficient counts, not only the ability: how much of the parent's answers is kept can
    only be learned from items the parent was sure of, so such items are picked too.

    Each next item comes from the stratum furthest below its share (size ** power, as in
    cabench.sampling.audit_order), so the first n items are a stratified panel for every n.
    candidates limits the items considered, which makes a large benchmark fast.
    """
    n_base = problem["n_base"]
    pool = np.arange(len(problem["X"])) if candidates is None else candidates
    X_all = problem["X"][:, :n_base]
    p = before_answers(problem, prior)
    w_all = np.clip(p * (1 - p), 1e-4, None)
    G = np.array([(t / np.sum(t) * w_all) @ X_all for t in targets]).T  # coefficients x targets
    X, w, strata = X_all[pool].astype(float), w_all[pool], strata[pool]
    states = []
    for scale in scales:
        cov = np.diag(scale / prior[1][:n_base])
        start = np.einsum("dt,de,et->t", G, cov, G)
        states.append({"cov": cov, "XG": X @ cov @ G, "var": (X @ cov * X).sum(1), "start": start})
    labels, stratum, sizes = np.unique(strata, return_inverse=True, return_counts=True)
    share = sizes**power / (sizes**power).sum()
    taken, open_items, chosen = np.zeros(len(labels)), np.ones(len(X), dtype=bool), []
    for t in range(k):
        deficit = np.where(taken < sizes, (t + 1) * share - taken, -np.inf)
        allowed = np.flatnonzero(open_items & (stratum == np.argmax(deficit)))
        gain = sum(
            (s["XG"][allowed] ** 2 / s["start"]).sum(1) / (1 / w[allowed] + s["var"][allowed])
            for s in states
        )
        item = allowed[np.argmax(gain)]
        chosen.append(item)
        open_items[item] = False
        taken[stratum[item]] += 1
        for s in states:
            c = s["cov"] @ X[item]
            size = 1 / w[item] + X[item] @ c
            Xc = X @ c
            s["cov"] -= np.outer(c, c) / size
            s["XG"] -= np.outer(Xc, c @ G) / size
            s["var"] -= Xc**2 / size
    return pool[np.array(chosen)]


def error_scale(estimate, error):
    """(a, b) of E|error| = a + b |estimate|, both at least zero, fitted on training pairs."""
    size, miss = np.abs(estimate), np.abs(error)
    b = np.cov(size, miss)[0, 1] / max(size.var(ddof=1), 1e-12)
    b = np.clip(b, 0, miss.mean() / max(size.mean(), 1e-12))  # the upper limit keeps a >= 0
    return miss.mean() - b * size.mean(), b


def fresh_share(learned, model):
    """How much the random answers still have to say about a learned estimate, from 0 to 1.

    The correction has seen those answers already, so on changes like the past ones they add little:
    model["fresh"], learned from past pairs. Beyond the range of past changes the forest cannot
    follow, and they count in full. In between the share grows with the size of the change."""
    size = np.minimum(np.abs(learned) / model["range"], 1)
    return model["fresh"] + (1 - model["fresh"]) * size**2


def learned_variance(learned, model):
    """Expected squared error of learned estimates of this size, if their errors are normal."""
    a, b = model["scale"]
    return np.pi / 2 * (a + b * np.abs(learned)) ** 2


def sample_variance(se, model):
    """Squared standard error of the unbiased estimate, half from this checkpoint's few answers and
    half from past pairs: a sample without surprises looks more exact than it is."""
    return (np.maximum(se, 1e-9) ** 2 + model["sample"]) / 2


def mix(learned, miss, variance, doubt, noise):
    """(learned + weight * miss, its expected absolute error), with the best weight for `miss`, an
    unbiased look at the learned estimate's error with squared standard error `noise`.

    `variance` is the learned estimate's expected squared error and `doubt` the part of it that miss
    can still correct. E|error| of a normal error is sqrt(2 / pi) times its standard deviation."""
    weight = doubt / (doubt + noise)
    left = (1 - weight) ** 2 * variance + weight**2 * noise
    return learned + weight * miss, np.sqrt(2 / np.pi * np.maximum(left, 1e-12))


def combine(learned, unbiased, se, model):
    """(learned estimates weighed against the unbiased ones, the expected absolute error)."""
    variance = learned_variance(learned, model)
    doubt = variance * fresh_share(learned, model)
    return mix(learned, unbiased - learned, variance, doubt, sample_variance(se, model))


FEATURES = ("estimate", "se", "asked_change", "learned_rate", "forgot_rate", "parent_score")


def correction_inputs(rows):
    """What the correction sees of a checkpoint: the IRT estimate and its se, the raw change
    and the learning and forgetting rates on the asked items, the parent's score, and how far
    cabench.regression's change is from the IRT estimate if it was used."""
    F = rows[list(FEATURES)].astype(float).fillna(0)
    others = {c: rows[c].astype(float) - F.estimate for c in COLUMNS if c in rows}
    return F.assign(gap=F.asked_change - F.estimate, size=F.estimate.abs(), **others)


def fit_correction(rows, n_trees=200, seed=0):
    """Learn from training pairs how to turn their IRT estimates into their true changes.

    rows has one row per training pair, evaluated with the same question design as the new
    checkpoint will be: FEATURES, unbiased, unbiased_se, true_change and lineage. A forest
    predicts the IRT estimate's error. Its own error on lineages it has not seen sets the
    weight of the unbiased estimate (combine): `scale` (error_scale), `fresh` and `range`
    (fresh_share) and `sample` (sample_variance).

    `past` is the rows with the change and expected error that the method gives each training
    pair when its lineage is unseen: what cabench.areas learns from.
    """
    F = correction_inputs(rows)
    estimate, truth = rows.estimate.to_numpy(float), rows.true_change.to_numpy(float)

    def forest():
        return ExtraTreesRegressor(n_trees, min_samples_leaf=5, random_state=seed)

    folds = GroupKFold(5).split(F, groups=rows.lineage)
    unseen = estimate + cross_val_predict(forest(), F, truth - estimate, cv=list(folds))
    unbiased, se = rows.unbiased.to_numpy(float), rows.unbiased_se.to_numpy(float)
    model = {"scale": error_scale(unseen, unseen - truth), "sample": np.mean(se**2), "fresh": 1.0,
             "range": max(np.quantile(np.abs(truth), 0.95), 1e-9)}  # fmt: skip
    variance = learned_variance(unseen, model)
    step = variance / (variance + sample_variance(se, model)) * (unbiased - unseen)
    used = (step * (truth - unseen)).sum() / max((step**2).sum(), 1e-12)
    model["fresh"] = float(np.clip(used, 0, 1))
    combined, expected = combine(unseen, unbiased, se, model)
    noise = sample_variance(se, model)
    model["past"] = rows.assign(change=combined, expected=expected, seen=unbiased, seen_var=noise)
    model["forest"] = forest().fit(F, truth - estimate)
    return model
