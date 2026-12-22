"""Other estimators on the tracker's MMLU-Pro runs, per subject and for the whole.

- V-optimal MIRT: `adaptive`, with questions of its own for every model (the same as original.py's),
  and `same questions`, with one V-optimal set for all models.
- tinyBenchmarks (Polo et al. 2024): K-means anchors on the item parameters, with the anchor
  estimate, p-IRT and gp-IRT.
- FAQ (Wu, Nair and Candes 2026): every question is drawn with a chance that depends on the answers
  so far, and the estimate corrects the factor model without bias. `FAQ, model only` leaves the
  correction out.
- mRMR++ (Bowyer, Locatelli and Cao 2026): a fixed set of questions chosen by mutual information,
  and kernel ridge regression from its answers to the scores. `kernel ridge, random questions` is
  the regression without the choice of questions.

All of them estimate one model's score. The change is either the estimate minus the base's known
score (`minus score`), or minus the same estimate for the base (`minus estimate`). They get the
tracker's bank and item parameters (FAQ with more dimensions, which was better for it). None was
published for changes by subject: that is our use.

Run: uv run --group irt --group matrix python scripts/irt/pro_methods.py <source> [k]
Sources are tracker.py's MMLU-Pro ones; writes results/irt/tracker/<source>_methods.parquet.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from original import adaptive_answers
from pro_data import OUT, context
from scipy.special import expit
from sklearn.feature_selection import mutual_info_regression
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from tracker import THREADS, folds_of, prepare

from cabench.design import parameter_context, static_design
from cabench.irt import fit_theta, gp_weight, irt_anchors, predict_proba

CHUNK = 32  # models sampled for at once, which limits the memory
BETA, TAU = 1.0, 0.05  # FAQ's policy, as published
RHO, GAMMA, FACTORS = 0.75, 0.75, 8  # the best for it on development fine-tunes


def tiny_benchmarks(fold, rows, W, k):
    """{name: scores of rows x targets}. W is questions x targets, with columns that sum to 1.

    The weight of the anchor estimate in gp-IRT is learned per target from the training children."""
    ctx, Y = fold["context"], fold["Y"]
    anchors, _ = irt_anchors(ctx["emb"], k, seed=0)
    centre = ctx["emb"][anchors]
    near = ((ctx["emb"][:, None] - centre) ** 2).sum(-1).argmin(1)
    weights = np.zeros((k, W.shape[1]))
    np.add.at(weights, near, W)  # an anchor speaks for the questions nearest to it
    seen = np.zeros(Y.shape[1], dtype=bool)
    seen[anchors] = True

    def both(rows):
        y = Y[rows]
        theta = fit_theta(y, np.tile(seen, (len(y), 1)), ctx["alpha"], ctx["beta"], ctx["theta"])
        return y[:, anchors] @ weights, np.where(
            seen, y, predict_proba(theta, ctx["alpha"], ctx["beta"])
        ) @ W

    index = {n: i for i, n in enumerate(fold["names"])}
    past = np.array([index[c] for c in fold["train"].child])
    truth, (anchor, pirt) = Y[past] @ W, both(past)
    share = np.array([gp_weight(a, p) for a, p in zip((anchor - truth).T, (pirt - truth).T,
                                                      strict=True)])  # fmt: skip
    anchor, pirt = both(rows)
    return {"tinyBenchmarks anchors": anchor, "tinyBenchmarks p-IRT": pirt,
            "tinyBenchmarks gp-IRT": share * anchor + (1 - share) * pirt}  # fmt: skip


def normal(h):
    return h / np.maximum(h.sum(1, keepdims=True), 1e-12)


def faq(Y, ctx, W, k, seed=0, rho=RHO, gamma=GAMMA):
    """(unbiased estimates, the factor model's own) for models x targets, from k drawn questions."""
    rng, m = np.random.default_rng(seed), np.arange(len(Y))
    V, b = ctx["alpha"].astype(float), ctx["beta"].astype(float)
    U = np.tile(ctx["theta"].mean(0).astype(float), (len(Y), 1))
    S = np.tile(np.cov(ctx["theta"].T), (len(Y), 1, 1))
    total, known, n = np.zeros((len(Y), W.shape[1])), np.zeros(Y.shape, dtype=bool), Y.shape[1]
    for t in range(k):
        p = expit(U @ V.T - b)
        w = p * (1 - p)
        VS = np.einsum("jd,mde->mje", V, S)
        toward = np.einsum("mje,me->mj", VS, w @ V / n)  # how it moves the mean of all answers
        gain = w * toward**2 / (1 + w * np.einsum("mje,je->mj", VS, V))
        a = max(0, 1 - t / (rho * k)) if rho else 0.0
        power = BETA * min(1, t / (gamma * k)) if gamma else BETA
        h = normal(((1 - a) * normal(np.sqrt(w)) + a * normal(gain)) ** power)
        q = TAU / n + (1 - TAU) * h
        j = (q.cumsum(1) > rng.random((len(Y), 1)) * q.sum(1, keepdims=True)).argmax(1)
        miss = Y[m, j] - p[m, j]
        total += p @ W + (miss / q[m, j])[:, None] * W[j]
        known[m, j] = True
        v, info = VS[m, j], w[m, j]
        spread = 1 + info * np.einsum("me,me->m", v, V[j])
        S = S - (info / spread)[:, None, None] * v[:, :, None] * v[:, None, :]
        U = U + np.einsum("mde,me->md", S, V[j]) * miss[:, None]
    return total / k, np.where(known, Y, expit(U @ V.T - b)) @ W


def mutual_information(x, X, ones):
    """Between one binary column x and every column of X, whose sums are `ones`."""
    n, both, mine = len(x), x @ X, x.sum()
    total = np.zeros(X.shape[1])
    for count, a, b in ((both, mine, ones), (mine - both, mine, n - ones),
                        (ones - both, n - mine, ones),
                        (n - mine - ones + both, n - mine, n - ones)):  # fmt: skip
        with np.errstate(divide="ignore", invalid="ignore"):
            total += np.where(count > 0, count / n * np.log(count * n / (a * b)), 0)
    return total


def mrmr(Y, score, k):
    """k questions, each the most informative about the score over what the earlier ones share."""
    relevant = mutual_info_regression(Y, score, discrete_features=True, n_neighbors=5)
    ones, shared, chosen = Y.sum(0), np.zeros(Y.shape[1]), [int(relevant.argmax())]
    while len(chosen) < k:
        shared += mutual_information(Y[:, chosen[-1]], Y, ones)
        value = relevant / np.maximum(shared / len(chosen), 1e-6)
        value[chosen] = -np.inf
        chosen.append(int(value.argmax()))
    return np.array(chosen)


def ridge_scores(fold, rows, W, chosen):
    """Scores of rows x targets from the chosen questions. The ridge is chosen on the bank by
    cross-validation."""
    bank, k = fold["Y"][fold["bank"]], len(chosen)
    truth = bank @ W
    # centred answers and a kernel scaled by k. As published, without them, it was worse
    centre, middle = bank[:, chosen].mean(0), truth.mean(0)
    model = KernelRidge(kernel="poly", degree=2, gamma=1 / k, coef0=1)
    search = GridSearchCV(model, {"alpha": np.logspace(-3, 2, 11)}, cv=5,
                          scoring="neg_mean_absolute_error")  # fmt: skip
    search.fit(bank[:, chosen] - centre, truth - middle)
    return search.predict(fold["Y"][np.ix_(rows, chosen)] - centre) + middle


def voptimal(fold, rows, W, k):
    """{name: scores of rows x targets} of the V-optimal MIRT, adaptive and with one fixed set."""
    Y, ctx = fold["Y"], fold["context"]
    ctx = parameter_context(*(ctx[n].astype(float) for n in ("theta", "alpha", "beta")))
    items = static_design(ctx, k)
    filled = ctx["predict"](ctx["infer"](Y[np.ix_(rows, items)].astype(float), items))
    filled[:, items] = Y[np.ix_(rows, items)]
    adaptive = adaptive_answers(fold, rows, np.ones(Y.shape[1]), k)
    return {"V-optimal adaptive": adaptive @ W, "V-optimal same questions": filled @ W}


def faq_context(source, number, fold):
    """FAQ's factor model: the same item model and bank with more dimensions."""
    Y = fold["Y"][fold["bank"]]
    own = source.startswith(("team", "ladders"))
    name = f"pro_own_{Y.shape[1]}" if own else f"pro_fold{number}"
    return context(Y, name, FACTORS)


def estimates(fold, rows, W, k, factors, seeds=3):
    """{(system, seed): scores of rows x targets}."""
    out = {(n, 0): v for n, v in tiny_benchmarks(fold, rows, W, k).items()}
    out |= {(n, 0): v for n, v in voptimal(fold, rows, W, k).items()}
    bank = fold["Y"][fold["bank"]]
    out["mRMR++", 0] = ridge_scores(fold, rows, W, mrmr(bank, bank.mean(1), k))
    parts = [rows[i : i + CHUNK] for i in range(0, len(rows), CHUNK)]
    with ThreadPoolExecutor(THREADS) as threads:
        for seed in range(seeds):
            chosen = np.random.default_rng(seed).choice(bank.shape[1], k, replace=False)
            out["kernel ridge, random questions", seed] = ridge_scores(fold, rows, W, chosen)

            def one(part, seed=seed):
                return faq(fold["Y"][part].astype(float), factors, W, k, [seed, part[0]])

            unbiased, model = zip(*threads.map(one, parts), strict=True)
            out["FAQ", seed] = np.vstack(unbiased)
            out["FAQ, model only", seed] = np.vstack(model)
    return out


def changes(fold, k, factors):
    """One row per system, way of taking the change, checkpoint and target."""
    _, targets = prepare(fold)
    W = np.column_stack([w / w.sum() for w in targets.values()])
    index = {n: i for i, n in enumerate(fold["names"])}
    cases = pd.DataFrame(
        [(run, base, t, c) for run, _, base, steps in fold["runs"] for t, c in enumerate(steps)],
        columns=["run", "base", "step", "checkpoint"],
    )
    child, base = (cases[c].map(index).to_numpy() for c in ("checkpoint", "base"))
    rows, at = np.unique(np.r_[child, base], return_inverse=True)
    at_child, at_base = at[: len(child)], at[len(child) :]
    truth, parts = fold["Y"][rows] @ W, []
    for (system, seed), scores in estimates(fold, rows, W, k, factors).items():
        for way, start in (("minus score", truth), ("minus estimate", scores)):
            change = scores[at_child] - start[at_base]
            true = truth[at_child] - truth[at_base]
            for j, target in enumerate(targets):
                parts.append(cases.assign(target=target, system=system, way=way, seed=seed,
                                          change=change[:, j], true_change=true[:, j]))  # fmt: skip
    return pd.concat(parts, ignore_index=True).assign(k=k)


def main():
    source, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    parts = []
    for number, fold in enumerate(folds_of(source)):
        parts.append(changes(fold, k, faq_context(source, number, fold)).assign(fold=number))
        part = np.where(parts[-1].target == "overall", "whole", "subject")
        error = 100 * (parts[-1].change - parts[-1].true_change).abs()
        table = error.groupby([parts[-1].system, parts[-1].way, part]).mean().unstack()
        print(f"{source} {number}\n{table.round(2).to_string()}", flush=True)
    pd.concat(parts).to_parquet(OUT / f"{source}_methods.parquet", index=False)


if __name__ == "__main__":
    main()
