"""Score change between a parent model and its fine-tuned child, from a few child answers.

Owners: A. Vijaykrishnan, A. Chitnis.

The parent has answered every item, the child only k of them. Item parameters stay frozen
and the child is modelled starting from the parent:

    logit P(child correct on i) = theta_parent . alpha_i - beta_i + x_i . b
    x_i = [alpha_i, parent's residual on i, how unsure the parent was, one indicator per subject]

b is the ability shift, how much of the parent's item-level behaviour the child keeps, a
term for items the parent was unsure of, and drift per subject. corrected_change uses random
items to remove the model's bias, so its interval holds even when the model is wrong.

parent_design picks V-optimal items for the score change, with an ability prior centred on the
parent.

Three choices keep the estimate unbiased for small and large changes (see the README):
the prior for b is centred on one fit pooled over training pairs, the ability shift has a
Cauchy prior, and predictions average over the uncertainty in b.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

from cabench.design import parameter_context, static_design

LEVELS = (80, 95)
SHIFT_NU = 1  # degrees of freedom of the Student-t prior on the ability shift: Cauchy


def find_pairs(models, rows):
    """Match matrix rows ("model_id@revision") to their parents through `parent_model`.

    Returns a (child, parent, root) table and the root of every row. The root is the top
    of the lineage, so a whole family can be held out together.
    """
    rows = pd.Index(rows)
    names = rows.str.rsplit("@", n=1).str[0]
    first_row = pd.Series(rows, index=names).groupby(level=0).first().to_dict()
    known = models.dropna(subset=["parent_model"]).drop_duplicates("model_id")
    parent_of = dict(zip(known.model_id, known.parent_model, strict=True))

    def root(name):
        seen = {name}
        while parent_of.get(name, name) not in seen:
            name = parent_of[name]
            seen.add(name)
        return name

    pairs = [
        {"child": row, "parent": first_row[parent_of[name]], "root": root(name)}
        for row, name in zip(rows, names, strict=True)
        if parent_of.get(name, name) != name and parent_of[name] in first_row
    ]
    roots = np.array([root(name) for name in names])
    return pd.DataFrame(pairs, columns=["child", "parent", "root"]), roots


def agreement(a, b):
    """Share of jointly answered items where both models are right or both wrong."""
    both = np.isfinite(a) & np.isfinite(b)
    return (a[both] == b[both]).mean()


def drop_near_duplicates(pairs, Y, rows, max_agreement=0.99):
    """Keep one child from each group of siblings that answer almost identically."""
    index = {row: i for i, row in enumerate(rows)}
    keep = []
    for _, siblings in pairs.groupby("parent", sort=False):
        kept = []
        for position, child in zip(siblings.index, siblings.child, strict=True):
            y = Y[index[child]]
            if all(agreement(y, Y[index[other]]) < max_agreement for other in kept):
                keep.append(position)
                kept.append(child)
    return pairs.loc[sorted(keep)].reset_index(drop=True)


def pair_problem(y_parent, y_child, alpha, beta, theta_train, subject_codes, n_subjects):
    """Everything the estimators need for one pair, on items both models answered."""
    both = np.flatnonzero(np.isfinite(y_parent) & np.isfinite(y_child))
    alpha, beta = alpha[both].astype(float), beta[both].astype(float)
    ctx = parameter_context(theta_train.astype(float), alpha, beta)
    y_parent, y_child = y_parent[both].astype(float), y_child[both].astype(float)
    # Row 1, the child fitted on all its answers, is only for the oracle and the prior.
    theta = ctx["infer"](np.vstack([y_parent, y_child]), np.arange(len(both)))
    offset = theta[0] @ alpha.T - beta
    subjects = np.eye(n_subjects)[subject_codes[both]]
    p_parent = expit(offset)
    # Informative designs pick items the parent was unsure of. With that design variable in
    # the model, choosing items on it no longer biases the fit (Little 2004).
    unsure = p_parent * (1 - p_parent)
    unsure = (unsure - unsure.mean()) / unsure.std()
    X = np.column_stack([alpha, y_parent - p_parent, unsure, subjects])
    return {
        "y_parent": y_parent,
        "y_child": y_child,
        "offset": offset,
        "X": X,
        "n_base": X.shape[1],
        "n_dims": alpha.shape[1],
        "ctx": ctx,
        "theta_parent": theta[0],
        "theta_child_full": theta[1],
        "true_change": (y_child - y_parent).mean(),
        "alpha": alpha,
        "subjects": subjects,
    }


def change_target(alpha, beta, theta):
    """V-optimal target for the score change: J J^T, J = d(mean P correct)/d(theta).

    With the parent fully evaluated, the variance of the estimated change is
    J^T Cov(theta_child) J, so this target makes the change precise rather than the mean
    logit. J is taken at the parent's ability, which assumes the child stays close to it.
    """
    p = expit(theta @ alpha.T - beta)
    J = ((p * (1 - p))[:, None] * alpha).mean(0)
    return np.outer(J, J)


def parent_context(problem, shifts, target=None):
    """Design context whose ability prior is centred on the parent.

    shifts are (child - parent) abilities from training pairs, so the prior is the
    parent's ability plus the typical fine-tuning shift and its spread.
    """
    ctx = problem["ctx"]
    theta = problem["theta_parent"] + shifts
    return parameter_context(theta, ctx["alpha"], ctx["beta"], target=target)


def power_allocation(strata, k, power=0.5):
    """{stratum: items} for a k-item panel, in proportion to stratum size ** power.

    power=1 is proportional (best for the overall score), 0 is equal (best for each
    stratum's own score); 0.5 is Bankier's (1988) compromise between the two, so a profile
    over subjects or benchmarks has every part measured. Largest remainders round it.
    """
    labels, sizes = np.unique(strata, return_counts=True)
    raw = k * sizes**power / (sizes**power).sum()
    n = np.minimum(np.floor(raw).astype(int), sizes)
    while n.sum() < min(k, sizes.sum()):  # again if a stratum is smaller than its share
        for i in np.argsort(-(raw - np.floor(raw))):
            if n.sum() < k and n[i] < sizes[i]:
                n[i] += 1
    return dict(zip(labels.tolist(), n.tolist(), strict=True))


def parent_design(problem, shifts, k, stratified=False, power=0.5):
    """k change V-optimal items chosen from the parent alone, before the child answers.

    Information is averaged over plausible child abilities (parent plus training shifts),
    so the items suit small and large shifts. Every checkpoint of a run can share them.
    stratified spreads the items over the subjects (or benchmarks) by power_allocation and
    picks V-optimal items within each; unstratified V-optimal can leave whole subjects out.
    power is power_allocation's: 0.5 by default, 0 for equal items per stratum.
    """
    ctx = problem["ctx"]
    target = change_target(ctx["alpha"], ctx["beta"], problem["theta_parent"])
    design_ctx = parent_context(problem, shifts, target)
    if not stratified:
        return static_design(design_ctx, k)
    strata = problem["subjects"].argmax(1)
    quota = power_allocation(strata, k, power)
    return static_design(design_ctx, k, strata=strata, quota=quota)


def prior_precision(b, prior, n_dims):
    """Prior precision at b: Student-t on the ability shift, Gaussian on the other terms.

    Written as a Gaussian whose precision falls as the shift moves away from the prior
    mean, so a large shift that the answers support is hardly shrunk. Refitting with these
    weights converges to the t prior's MAP.
    """
    mean, precision = prior[0][: len(b)], prior[1][: len(b)].copy()
    z2 = (b[:n_dims] - mean[:n_dims]) ** 2 * precision[:n_dims]
    precision[:n_dims] *= (SHIFT_NU + 1) / (SHIFT_NU + z2)
    return precision


def fit_coefficients(problem, items, prior, n_columns=None, y=None):
    """MAP estimate of b by damped Newton, using the first n_columns of X.

    y, one answer per entry of items, replaces the child's own answers."""
    X = problem["X"][items, :n_columns]
    y, offset = problem["y_child"][items] if y is None else y, problem["offset"][items]
    mean = prior[0][: X.shape[1]]
    b = mean.copy()
    for _ in range(100):
        precision = prior_precision(b, prior, problem["n_dims"])
        p = expit(offset + X @ b)
        gradient = X.T @ (p - y) + precision * (b - mean)
        hessian = (X.T * (p * (1 - p))) @ X + np.diag(precision)
        step = np.linalg.solve(hessian, gradient)
        step /= max(1, np.abs(step).max())  # keeps separable small samples from diverging
        b -= step
        if np.abs(step).max() < 1e-6:
            break
    return b


def posterior(problem, items, prior, n_columns=None, y=None):
    """(b, its Laplace covariance, P(child correct) on every item) from answers on `items`.

    y is fit_coefficients's.

    Predictions average over the uncertainty in b (MacKay's probit correction). Plugging in
    the MAP instead gives predictions that are too extreme when few answers were seen, which
    biases the mean score.
    """
    b = fit_coefficients(problem, items, prior, n_columns, y)
    X = problem["X"][:, : len(b)]
    z = problem["offset"] + X @ b
    p = expit(z[items])
    precision = prior_precision(b, prior, problem["n_dims"])
    information = (X[items].T * (p * (1 - p))) @ X[items]
    covariance = np.linalg.inv(information + np.diag(precision))
    variance = ((X @ covariance) * X).sum(1)
    return b, covariance, expit(z / np.sqrt(1 + np.pi * variance / 8))


def predict_child(problem, items, prior, n_columns=None):
    """P(child correct) on every item, fitted from the child's answers on `items`."""
    return posterior(problem, items, prior, n_columns)[2]


def pooled_coefficients(problems, n_columns):
    """One b fitted to every training child at once, with a weak prior.

    The subject indicators act as intercepts, so this fit reproduces the training
    children's mean answers and implies their average change. The mean of per-pair fits
    does not: the change is nonlinear in b, and that mean implied too large a change.
    """
    b, precision = np.zeros(n_columns), np.full(n_columns, 0.01)
    for _ in range(50):
        gradient, hessian = precision * b, np.diag(precision)
        for problem in problems:
            X = problem["X"][:, :n_columns]
            p = expit(problem["offset"] + X @ b)
            gradient = gradient + X.T @ (p - problem["y_child"])
            hessian = hessian + (X.T * (p * (1 - p))) @ X
        step = np.linalg.solve(hessian, gradient)
        step /= max(1, np.abs(step).max())
        b -= step
        if np.abs(step).max() < 1e-6:
            break
    return b


def learn_prior(problems, n_columns=None):
    """Prior for b from fully observed training pairs, on the first n_columns.

    Centred on the pooled fit; the spread is how much per-pair fits vary.
    """
    n_columns = n_columns or problems[0]["X"].shape[1]
    flat = np.zeros(n_columns), np.full(n_columns, 0.01)
    b = np.array([fit_coefficients(p, np.arange(len(p["X"])), flat, n_columns) for p in problems])
    return pooled_coefficients(problems, n_columns), 1 / (b.var(0) + 1e-3)


def paired_change(problem, items):
    """Mean answer difference on the items: the no-IRT baseline. Returns (change, residuals)."""
    residuals = problem["y_child"][items] - problem["y_parent"][items]
    return residuals.mean(), residuals


def model_change(problem, items, prior, n_columns=None):
    """Change predicted by the parent-based model, using the real answers where seen."""
    p = predict_child(problem, items, prior, n_columns)
    p[items] = problem["y_child"][items]
    return (p - problem["y_parent"]).mean()


def corrected_change(problem, items, prior, n_columns=None):
    """model_change with its bias removed. `items` must be a random sample.

    Each half of the items fits the model that corrects the other half, as in
    prediction-powered inference. Returns (change, residuals).
    """
    halves = items[::2], items[1::2]
    estimate, residuals = 0, []
    for fit, held in (halves, halves[::-1]):
        p = predict_child(problem, fit, prior, n_columns)
        r = problem["y_child"][held] - p[held]
        estimate += len(held) / len(items) * (p.mean() + r.mean())
        residuals.append(r)
    return estimate - problem["y_parent"].mean(), np.concatenate(residuals)


def change_interval(change, residuals, n_items):
    """Normal 80% / 95% intervals for a random sample of n_items without replacement.

    One pseudo-flip (as in Agresti-Min) keeps the width above zero when none were seen.
    """
    n = len(residuals)
    spread = ((residuals - residuals.mean()) ** 2).sum() + 1
    se = np.sqrt(spread * (1 - n / n_items)) / (n + 2)
    row = {}
    for level in LEVELS:
        half_width = norm.ppf(0.5 + level / 200) * se
        row[f"low_{level}"], row[f"high_{level}"] = change - half_width, change + half_width
    return row


def heldout_losses(problem, prior, seed=0):
    """Log loss on a hidden half of the items as the child model gets more terms.

    If frozen item parameters were enough, the extra terms would barely help.
    """
    order = np.random.default_rng(seed).permutation(len(problem["X"]))
    fit, held = np.array_split(order, 2)
    d, y = problem["n_dims"], problem["y_child"][held]
    levels = {"ability shift": d, "+ parent answers": d + 2, "+ subject drift": None}
    losses = {}
    for name, n_columns in levels.items():
        p = predict_child(problem, fit, prior, n_columns)[held]
        p = np.clip(p, 1e-8, 1 - 1e-8)
        losses[name] = -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()
    return losses
