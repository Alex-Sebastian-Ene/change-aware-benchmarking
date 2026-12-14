"""Is forgetting low-rank across models made from one base, and can a few questions
forecast the rest?

After Jin and Ren (2025), who found that a few factors describe which examples which
fine-tunes forget, and forecast a new fine-tune's forgetting from a small seed set.

A forgetting matrix has one row per model made from a base (a fine-tune or an ablated
copy) and one column per question the base answered right. An entry says how much the
model forgot that question:
- `flip`: 1 if the model now answers it wrong, 0 if still right;
- `logp`: log p_base(right option) - log p_model(right option), with the probabilities
  renormalised over the options (cabench.confidence), so positive means forgotten. It needs
  the option log-likelihoods, which our own scoring and the ablation test bed store.

`variance_explained` fits an additive model (a row effect, how much a model forgets, plus a
column effect, how fragile a question is) and the best rank-k approximations, in sample and
on held-out entries, beside a null where each row's entries are shuffled.

`forecast` holds out models, reveals a held-out model's entries on a few random seed
questions, and ranks the other questions by how likely they are to have flipped:
- `random`: no information;
- `fragility`: how often the training models forgot each question (ignores the seeds);
- `low_rank`: the training models' question factors, with the new model's weights on them
  estimated from the seeds (Bayesian regression whose prior is the spread of the training
  models' weights, so with no seeds it is `fragility`);
- `similar`: a weighted average of the training models, each weighted by how well it
  matches the seeds (the posterior if the new model behaved like one of them);
- `base_confidence`, where the base's option log-likelihoods are stored: how small the
  base's margin was, the log-odds of the right option over the best wrong one (needs no
  other model and no seeds).
Each is scored by average precision and by F1 when predicting as many flips as the seeds
suggest (their flip rate, shrunk towards the training models' rate). To forecast flips from
drops in the right option's log-odds margin, pass the drops minus the base's margin: a
question flips when its drop exceeds that margin.
"""

import numpy as np
import pandas as pd
from scipy.special import softmax

METHODS = ("random", "fragility", "low_rank", "similar")


def additive(F, observed=None) -> np.ndarray:
    """mean + row effect + column effect, fitted by alternating means over the observed
    entries (exact in one round when every entry is observed)."""
    W = np.ones(F.shape) if observed is None else observed.astype(np.float64)
    X = np.where(W > 0, F, 0.0)
    n_rows, n_cols = W.sum(1), W.sum(0)
    sum_rows, sum_cols = X.sum(1), X.sum(0)
    mu = X.sum() / W.sum()
    row, col = np.zeros(F.shape[0]), np.zeros(F.shape[1])
    for _ in range(1 if observed is None else 50):
        row = (sum_rows - mu * n_rows - W @ col) / np.maximum(n_rows, 1)
        col = (sum_cols - mu * n_cols - row @ W) / np.maximum(n_cols, 1)
    return mu + row[:, None] + col[None, :]


def _truncated(X: np.ndarray, k: int) -> np.ndarray:
    """Best rank-k approximation of a full matrix (through the smaller Gram matrix)."""
    if X.shape[0] <= X.shape[1]:
        U = np.linalg.eigh(X @ X.T)[1][:, -k:]
        return U @ (U.T @ X)
    V = np.linalg.eigh(X.T @ X)[1][:, -k:]
    return (X @ V) @ V.T


def rank_k(F, k: int, observed, start=None, iters: int = 100,
           tol: float = 1e-4) -> np.ndarray:
    """Best rank-k approximation of F from its observed entries, by hard imputation: fill
    the missing entries from the current fit (at first `start`, by default the additive
    fit) and refit, until the filled values settle (or `iters` rounds)."""
    X = np.where(observed, F, additive(F, observed) if start is None else start)
    missing, scale = ~observed, F[observed].std()
    for _ in range(iters):
        fit = _truncated(X, k)
        change = np.sqrt(((fit - X)[missing] ** 2).mean())
        X = np.where(observed, F, fit)
        if change < tol * scale:
            break
    return fit


def r2(F, fit, entries=None) -> float:
    """Share of the variance of F's entries (all, or those in `entries`) the fit explains."""
    y, f = (F, fit) if entries is None else (F[entries], fit[entries])
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - f) ** 2).sum() / total) if total > 0 else np.nan


def variance_explained(F, ranks=(1, 2, 3, 4, 5), holdout: float = 0.1,
                       rng=None) -> pd.DataFrame:
    """In-sample and held-out R^2 of the additive model and of rank-k fits, and the same
    after each row's entries are shuffled. The shuffled matrix has no question structure,
    so its in-sample R^2 is what fitting noise alone gives, and its held-out R^2 is about 0."""
    rng = np.random.default_rng(rng)
    F = np.asarray(F, dtype=np.float64)
    held = rng.random(F.shape) < holdout
    seen = ~held
    null = rng.permuted(F, axis=1)

    def scores(name, fit, null_fit, fit_seen, null_fit_seen) -> dict:
        return {"model": name, "r2_fit": r2(F, fit), "r2_fit_shuffled": r2(null, null_fit),
                "r2_heldout": r2(F, fit_seen, held),
                "r2_heldout_shuffled": r2(null, null_fit_seen, held)}

    # Each held-out fit starts the next rank's imputation.
    fit_seen, null_fit_seen = additive(F, seen), additive(null, seen)
    rows = [scores("additive", additive(F), additive(null), fit_seen, null_fit_seen)]
    for k in ranks:
        if k >= min(F.shape):
            break
        fit_seen = rank_k(F, k, seen, fit_seen)
        null_fit_seen = rank_k(null, k, seen, null_fit_seen)
        rows.append(scores(f"rank {k}", _truncated(F, k), _truncated(null, k), fit_seen,
                           null_fit_seen))
    return pd.DataFrame(rows)


class Factors:
    """Question factors of a set of training models' forgetting, to forecast a new model's
    from a few of its entries (see `forecast`)."""

    def __init__(self, train, rank: int):
        self.train = np.asarray(train, dtype=np.float64)
        self.mean = self.train.mean(0)
        X = self.train - self.mean
        k = min(rank, len(X) - 1)
        w, U = np.linalg.eigh(X @ X.T)
        # Floors: duplicate models leave zero eigenvalues, and k = models - 1 no residual.
        w, U = np.maximum(w[::-1][:k], 1e-12), U[:, ::-1][:, :k]
        s = np.sqrt(w)
        self.V = (U.T @ X) / s[:, None]  # k x questions, orthonormal rows
        C = U * s  # each training model's weights: X is about C @ V
        self.prior_precision = np.diag(1 / np.maximum((C ** 2).mean(0), 1e-12))
        self.noise = max(float(((X - C @ self.V) ** 2).mean()), 1e-12)

    def low_rank(self, seeds, values) -> np.ndarray:
        """Posterior mean of the new model's row (the training mean when there are no seeds)."""
        A = self.V[:, seeds].T
        precision = A.T @ A / self.noise + self.prior_precision
        weights = np.linalg.solve(precision, A.T @ (values - self.mean[seeds]) / self.noise)
        return self.mean + weights @ self.V

    def similar(self, seeds, values) -> np.ndarray:
        d = ((self.train[:, seeds] - values) ** 2).sum(1)
        return softmax(-d / (2 * self.noise)) @ self.train


def ranked(scores, rng) -> np.ndarray:
    """Positions from highest to lowest score, ties in random order."""
    return np.lexsort((rng.random(len(scores)), -np.asarray(scores)))


def average_precision(order, y) -> float:
    hits = np.asarray(y, dtype=np.float64)[order]
    if hits.sum() == 0:
        return np.nan
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def f1_top(order, y, n: int) -> float:
    """F1 when the first n positions of `order` are predicted positive."""
    y = np.asarray(y, dtype=bool)
    positives = y.sum()
    if positives == 0:
        return np.nan
    return float(2 * y[order[:n]].sum() / (n + positives))


def _folds(groups, folds: int, rng) -> list[np.ndarray]:
    """Held-out row sets: one per group, or `folds` sets of whole groups when there are
    more than 30 groups."""
    codes, names = pd.factorize(pd.Series(groups))
    if len(names) <= 30:
        return [np.flatnonzero(codes == g) for g in range(len(names))]
    which = rng.permutation(len(names)) % folds
    return [np.flatnonzero(np.isin(codes, np.flatnonzero(which == f))) for f in range(folds)]


def forecast(F, flips, groups=None, seed_sizes=(10, 30, 100), draws: int = 10,
             rank: int = 3, folds: int = 5, rng=None, test=None, prior_strength: float = 10,
             methods=METHODS, base_doubt=None) -> pd.DataFrame:
    """Forecast each held-out model's flips from its entries on random seed questions.

    F holds the signal the forecasters see (flips or log-probability drops) and `flips` the
    0/1 flips to predict, one row per model. Without `test`, the rows are held out a group
    at a time (`groups`; whole groups of more than 30 go `folds` at a time) and forecast
    from the rest. With `test=(F_test, flips_test)`, every row of F trains and the test
    rows are forecast. One row per held-out model, seed count, draw and method; models
    whose training set would hold fewer than 2 models are skipped. With `base_doubt`, one
    value per question (such as minus the base's margin), the method `base_confidence`
    also ranks questions by it: the base's own doubt, with no other models.
    """
    rng = np.random.default_rng(rng)
    F, flips = np.asarray(F, dtype=np.float64), np.asarray(flips, dtype=bool)
    if base_doubt is not None:
        methods = (*methods, "base_confidence")
        base_doubt = np.asarray(base_doubt, dtype=np.float64)
    if test is None:
        groups = np.arange(len(F)) if groups is None else np.asarray(groups)

        def split(held):
            train = np.setdiff1d(np.arange(len(F)), held)
            return F[train], flips[train], F[held], flips[held], held

        blocks = map(split, _folds(groups, folds, rng))  # one fold's copies at a time
    else:
        F_test, flips_test = np.asarray(test[0], dtype=np.float64), np.asarray(test[1], bool)
        blocks = [(F, flips, F_test, flips_test, np.arange(len(F_test)))]
    n_questions = F.shape[1]
    out = []
    for F_train, flips_train, F_held, flips_held, rows in blocks:
        if len(F_train) < 2:  # a family of one group has nothing to learn from
            continue
        factors = Factors(F_train, rank)
        base_rate = flips_train.mean()
        for f, y_all, row in zip(F_held, flips_held, rows, strict=True):
            for s in seed_sizes:
                for draw in range(draws):
                    seeds = rng.choice(n_questions, size=s, replace=False)
                    rest = np.ones(n_questions, bool)
                    rest[seeds] = False
                    y = y_all[rest]
                    rate = (y_all[seeds].sum() + prior_strength * base_rate) / (
                        s + prior_strength)
                    n = max(1, round(rate * rest.sum()))
                    for method in methods:
                        if method == "random":
                            scores = rng.random(n_questions)
                        elif method == "fragility":
                            scores = factors.mean
                        elif method == "low_rank":
                            scores = factors.low_rank(seeds, f[seeds])
                        elif method == "similar":
                            scores = factors.similar(seeds, f[seeds])
                        else:
                            scores = base_doubt
                        order = ranked(scores[rest], rng)
                        out.append({"row": int(row), "seeds": s, "draw": draw,
                                    "method": method, "f1": f1_top(order, y, n),
                                    "average_precision": average_precision(order, y)})
    return pd.DataFrame(out)
