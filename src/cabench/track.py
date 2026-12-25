"""Estimate a model's overall capability at every checkpoint of a training run.

Owners: A. Vijaykrishnan, A. Chitnis.

The base model has answered every question, or some of them (ask_base). Each checkpoint answers
about 200: a panel chosen from the base to reveal change (changespace.change_panel), the same for
every checkpoint, and a random sample. checkpoint_rows turns a run's answers into one row per
checkpoint and target (each benchmark, and all of them counted equally):

1. The parent-conditioned IRT model (cabench.pairs) fitted on the checkpoint's answers and, with
   weights, those of the earlier checkpoints it attends to.
2. An unbiased estimate: the model's predictions, corrected by the random sample.

learn_corrections and correct_rows add a forest that has learned from past parent and child
pairs how the IRT estimate is wrong (changespace.fit_correction). attend then looks back over the
run. The model changes from one checkpoint to the next, but the way the estimate is wrong about
it hardly does. So every checkpoint attends to the errors seen at the earlier ones that are near it
and like it (run_attention). Once a run has a few checkpoints, smooth_run also uses that it usually
moves steadily: a line through the earlier estimates corrects the new one, unless they disagree.
follow_run puts it together.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from cabench.changespace import (
    change_panel,
    combine,
    correction_inputs,
    fit_correction,
    fresh_share,
    learned_variance,
    mix,
    sample_variance,
)
from cabench.design import theta_covariance
from cabench.pairs import learn_prior, pair_problem, posterior
from cabench.regression import add_regression, regress
from cabench.sampling import audit_order, difference_change

OVERALL = "overall"
LOOK_BACK = ["change", "expected", "seen", "seen_var"]  # what attend returns
CANDIDATES = 3000  # questions the change panel chooses from, a random share of the bank


def capability_targets(benchmark, topics=None):
    """{target: question weights}: overall, every benchmark, and any 0/1 topic masks.

    Overall counts every benchmark the same, whatever its number of questions.
    """
    benchmark = pd.Series(np.asarray(benchmark))
    overall = 1 / benchmark.map(benchmark.value_counts()).to_numpy(float)
    parts = {b: (benchmark == b).to_numpy(float) for b in benchmark.unique()}
    return {OVERALL: overall, **parts, **(topics or {})}


def run_problem(y_base, context, codes, bank=()):
    """The IRT problem of a run, from the base model's answers. No checkpoint is in it.

    Where the base was not asked (NaN), its answer is what the models of the bank that answer like
    it say (cabench.regression), or else what its abilities predict. `p_parent` has the abilities'
    prediction for every question."""
    parameters = context["alpha"], context["beta"], context["theta"]
    known, partial = np.isfinite(y_base), {}
    if not known.all():
        alpha, beta, _ = (v.astype(float) for v in parameters)
        theta = fit_ability(y_base[known], alpha[known], beta[known], context["theta"])
        partial = {"p_parent": expit(alpha @ theta - beta)}
        guess = partial["p_parent"]
        if len(bank):
            guess = np.clip(regress(bank[:, known], bank, y_base[None, known])[0][0], 0.01, 0.99)
        y_base = np.where(known, y_base, guess)
    problem = pair_problem(y_base, y_base, *parameters, codes, codes.max() + 1)
    unknown = np.full(len(y_base), np.nan)
    return {**problem, "X": problem["X"].astype(np.float32), "y_child": unknown, **partial}


def ask_base(
    y_base, n, context, codes, prior, strata, targets, k, n_checkpoints, rng, power=0.0, bank=()
):
    """(the base's answers, problem, panel, samples) when the base is not fully evaluated.

    The base answers n random questions, the checkpoints' random questions come from these, and the
    panel is chosen from the rest and answered by the base too: n + k // 2 in all. Only those are
    read from y_base. The others are NaN in the answers that are returned."""
    everything = np.ones(len(strata), dtype=bool)
    first = audit_order(strata, everything, rng, n, power)

    def seen(asked):
        answers = np.full(len(strata), np.nan)
        answers[asked] = y_base[asked]
        return answers

    start = run_problem(seen(first), context, codes, bank)
    panel, samples = questions(
        start, prior, strata, targets, k, n_checkpoints, rng, power=power, among=first
    )
    answers = seen(np.r_[first, panel])
    return answers, run_problem(answers, context, codes, bank), panel, samples


def questions(problem, prior, strata, targets, k, n_checkpoints, rng, power=0.0, among=None):
    """(panel, samples): k // 2 panel questions for the run, and each checkpoint's random ones.

    Samples are stratified over `strata` and new questions every time, until the bank runs out and
    they start again.
    If `among` is given, the samples are from those questions and the panel from the others.
    """
    everything = np.ones(len(strata), dtype=bool)
    if among is not None:
        everything[among] = False
    pool = audit_order(strata, everything, rng, CANDIDATES, 1.0)
    n_panel, n_sample = k // 2, k - k // 2
    weights = list(targets.values())
    panel = change_panel(problem, prior, n_panel, weights, strata, power, candidates=pool)
    available = everything.copy()
    available[panel] = False
    if among is not None:
        available = ~everything
    if available.sum() < n_sample:
        raise ValueError(f"{available.sum()} questions are left to draw {n_sample} at random from")
    samples = []
    while len(samples) < n_checkpoints:
        order = audit_order(strata, available, rng, n_checkpoints * n_sample, power)
        samples += [order[i : i + n_sample] for i in range(0, len(order) - n_sample + 1, n_sample)]
    return panel, samples[:n_checkpoints]


def checkpoint_rows(problem, prior, answers, panel, samples, targets, strata):
    """One row per checkpoint and target, in order, from sparse answers.

    answers[t] holds checkpoint t's answers on every question, or NaN where it was not asked.
    Only those on the panel and samples[t] are read.
    """
    y_base, n_base = problem["y_parent"], problem["n_base"]
    known, p_base = np.zeros(len(y_base), dtype=bool), problem.get("p_parent")
    known[panel] = True
    blind = problem
    if p_base is not None:  # predictions for the sample may not use the base's answers to it
        residual = np.where(known, y_base - p_base, 0)
        blind = {**problem, "X": problem["X"].copy()}
        blind["X"][:, problem["n_dims"]] = residual
    rows = []
    for t, sample in enumerate(samples):
        items = np.r_[panel, sample]
        y = np.full(len(y_base), np.nan)
        y[items] = answers[t][items]
        # predictions made before the sample is seen keep the corrected estimate unbiased
        before = posterior(blind, panel, prior, n_base, y[panel])[2]
        b, covariance, p = posterior(problem, items, prior, n_base, y[items])
        filled = np.where(np.isnan(y), p, y)
        unseen = np.isnan(y)
        for target, weight in targets.items():
            w = weight / weight.sum()
            slope = (w * unseen * p * (1 - p)) @ problem["X"][:, :n_base]
            noise = ((w * unseen) ** 2 * p * (1 - p)).sum()
            unbiased, unbiased_se = difference_change(
                y, y_base, before, known, sample, strata, weight, p_base
            )
            asked = items[weight[items] > 0]
            wrong, right = asked[y_base[asked] == 0], asked[y_base[asked] == 1]
            rows.append(
                {
                    "step": t,
                    "target": target,
                    "estimate": w @ (filled - y_base),
                    "se": np.sqrt(slope @ covariance @ slope + noise),
                    "unbiased": unbiased,
                    "unbiased_se": unbiased_se,
                    "asked_change": (y - y_base)[asked].mean() if len(asked) else 0.0,
                    "learned_rate": y[wrong].mean() if len(wrong) else 0.0,
                    "forgot_rate": 1 - y[right].mean() if len(right) else 0.0,
                    "parent_score": w @ y_base,
                }
            )
    return pd.DataFrame(rows)


def learn_prior_both_ways(pairs):
    """The IRT prior from training pairs' problems, used both ways round.

    pairs is a list of (y_parent, y_child, problem of the parent, problem of the child).
    """
    problems = [{**p, "y_child": y_child} for _, y_child, p, _ in pairs]
    problems += [{**c, "y_child": y_parent} for y_parent, _, _, c in pairs]
    return learn_prior(problems)


def learn_corrections(rows):
    """{target: forest and error scale}, from past pairs' rows with true_change and lineage."""
    return {target: fit_correction(g) for target, g in rows.groupby("target")}


def correct_rows(rows, corrections):
    """Add `learned`, the corrected IRT estimate, `change`, the estimate that uses the checkpoint
    alone (learned, weighed against unbiased) and `expected`, its expected absolute error.

    `learned_var`, `sample_var` and `fresh` are what attend needs to weigh them over a run.
    """
    parts = []
    for target, g in rows.groupby("target"):
        model = corrections[target]
        learned = g.estimate.to_numpy(float) + model["forest"].predict(correction_inputs(g))
        change, expected = combine(learned, g.unbiased.to_numpy(float), g.unbiased_se, model)
        parts.append(
            g.assign(
                learned=learned,
                learned_var=learned_variance(learned, model),
                sample_var=sample_variance(g.unbiased_se, model),
                fresh=fresh_share(learned, model),
                change=change,
                expected=expected,
            )
        )
    return pd.concat(parts).sort_index()


def run_attention(overall, reach, jump=0.04):
    """weights[t, s]: how much checkpoint t attends to checkpoint s <= t, at most 1.

    overall holds every checkpoint's own estimate of the overall change. The weight is one half
    for a checkpoint `reach` steps back, or one that looks `jump` better or worse, so a sudden
    gain or loss makes a checkpoint ignore what came before it.
    """
    steps, overall = np.arange(len(overall)), np.asarray(overall, dtype=float)
    lag, gap = steps[:, None] - steps, overall[:, None] - overall
    return np.tril(1 / (1 + (lag / reach) ** 2 + (gap / jump) ** 2))


def attend(g, weights):
    """Change at every checkpoint of one run and target, using what earlier ones showed.

    At every checkpoint the unbiased estimate minus the corrected one is a look at the correction's
    error on this run. Their weighted mean is added to the corrected estimate, shrunk by how noisy
    that mean is (changespace.mix). The checkpoint's own answers have been used by the correction,
    those of the others have not, so its own share of the weights counts as changespace.fresh_share
    says. Returns the change, its expected absolute error, `seen`, the corrected estimate with the
    mean miss added in full (unbiased, but noisy), and the squared standard error of that.
    """
    learned, variance = g.learned.to_numpy(float), g.learned_var.to_numpy(float)
    W = weights / weights.sum(1, keepdims=True)
    miss = W @ (g.unbiased.to_numpy(float) - learned)
    noise = W**2 @ g.sample_var.to_numpy(float)
    doubt = variance * (1 - np.diag(W) * (1 - g.fresh.to_numpy(float)))
    change, expected = mix(learned, miss, variance, doubt, noise)
    return change, expected, learned + miss, noise


def pull_share(gap, expected, width):
    """The share of a correction that is used: one half at a gap of `width` expected errors."""
    variance = np.maximum(expected, 1e-4) ** 2
    return variance / (variance + (gap / width) ** 2)


def line_weights(weights, ahead=0):
    """H, checkpoints x checkpoints: H @ estimates is a line through the estimates up to `ahead`
    checkpoints before each one, read at that checkpoint.

    weights are run_attention's. The small ridge on the slope keeps the first lines flat."""
    H = np.zeros_like(weights)
    for t in range(ahead, len(weights)):
        n = t + 1 - ahead
        w, X = weights[n - 1, :n], np.column_stack([np.ones(n), np.arange(n) - t])
        H[t, :n] = np.linalg.solve((X.T * w) @ X + np.diag([0, 1]), X.T * w)[0]
    return H


def smooth_run(rows, reach=15, start=4):
    """One run's rows with `change` pulled towards its trend. The first `start` checkpoints stay.

    The pull is small for a checkpoint far from what the earlier ones forecast, so a sudden loss
    stays visible. `expected` becomes the error that is left if the checkpoints' errors are
    independent."""
    weights = run_attention(rows[rows.target == OVERALL].sort_values("step").change, reach)
    H, forecast = line_weights(weights), line_weights(weights, ahead=1)
    rows = rows.assign(change=rows.change.astype(float), expected=rows.expected.astype(float))
    for _, g in rows.groupby("target"):
        g = g.sort_values("step")
        change, expected = g.change.to_numpy(), g.expected.to_numpy()
        share = pull_share(forecast @ change - change, expected, 3)[:, None]
        mixed = (1 - share) * np.eye(len(g)) + share * H
        smooth = np.column_stack([mixed @ change, expected * np.sqrt((mixed**2).sum(1))])
        rows.loc[g.index[start:], ["change", "expected"]] = smooth[start:]
    return rows


def fit_ability(y, alpha, beta, population):
    """One model's abilities from its answers, with the Gaussian prior of `population`'s abilities.

    The same estimate as design.infer_theta, much faster for one model with many answers."""
    mean, precision = population.mean(0), np.linalg.inv(theta_covariance(population))

    def loss(theta):
        z, d = alpha @ theta - beta, theta - mean
        return (np.logaddexp(0, z) - y * z).sum() + 0.5 * d @ precision @ d

    theta = mean.copy()
    for _ in range(50):
        p = expit(alpha @ theta - beta)
        gradient = alpha.T @ (p - y) + precision @ (theta - mean)
        step = np.linalg.solve((alpha.T * (p * (1 - p))) @ alpha + precision, gradient)
        if np.abs(step).max() < 1e-6:
            break
        size, now = 1.0, loss(theta)
        while size > 1e-6 and loss(theta - size * step) > now - 1e-4 * size * gradient @ step:
            size /= 2
        theta = theta - size * step
    return theta


def follow_run(
    problem, prior, corrections, answers, panel, samples, targets, strata, reach=15, bank=None
):
    """The tracker's rows for one run: checkpoint_rows with `change`, the final estimate.

    bank is cabench.regression's, if the corrections have learned from it too.
    `alone` is the estimate that does not look back and `expected` its expected error. The one that
    attend and smooth_run give shrinks along a run, but the checkpoints share errors that do not.
    Only checkpoints up to t are used for t, so the rows are what a live run would have given.
    """
    rows = checkpoint_rows(problem, prior, answers, panel, samples, targets, strata)
    if bank is not None:
        y_base = problem["y_parent"]
        rows = add_regression(rows, bank, y_base, answers, panel, samples, targets)
    rows = correct_rows(rows, corrections)
    expected = rows.expected
    rows = rows.assign(alone=rows.change, seen=0.0, seen_var=0.0)
    weights = run_attention(rows[rows.target == OVERALL].learned, reach)
    for _, g in rows.groupby("target"):
        rows.loc[g.index, LOOK_BACK] = np.column_stack(attend(g, weights))
    return smooth_run(rows, reach).assign(expected=expected)
