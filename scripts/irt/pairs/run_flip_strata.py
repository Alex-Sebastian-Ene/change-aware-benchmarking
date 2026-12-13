"""Flip-stratified paired and corrected estimators in the pair protocol.

Uniform `random + paired` and `random + corrected parent model` are computed exactly as in
run_pairs.evaluate_pair (same orders, same fits), next to the flip-strata versions; the V-optimal
and IRT-gap methods are not rerun. run_stopping_wor.py and run_liu_zhang.py import this module for
its pairs, folds and maps (importing it builds them; it fits nothing), and run_liu_zhang.py also
for `evaluate_pair` and `save`.

Inputs: as run_own_pairs.py for the mode, plus the test-bed package for the flip maps and our
fine-tune package's `models.csv` (twins' bases).
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_flips/` (`pairs.csv`, `predictions.csv`,
`heldout_losses.csv`, `summary.csv`); `--smoke` writes `..._flips_smoke/`.
Overrides: `run_pairs.evaluate_pair` is replaced by this module's `evaluate_pair`.

    uv run --group irt python scripts/irt/pairs/run_flip_strata.py <mode> [--smoke]

with <mode> one of extended, ownruns, testbed.
"""

import flip_maps as fm
import numpy as np
import pandas as pd
import run_own_pairs as op  # reads the mode from argv; puts scripts/irt on the path
import run_pairs as rp
from scipy.stats import norm

from cabench.pairs import LEVELS, change_interval, corrected_change, paired_change, predict_child

PS, CS = "random + paired, flip strata", "random + corrected, flip strata"
SHARED = ", shared guard"
CROSS = " (cross-lineage map)"
STRATA_SEED = 2026

Y, NAMES, ITEMS, PAIRS, ROOTS, ITEM_IDX = op.build()
ROW = {n: i for i, n in enumerate(NAMES)}
FOLDS = rp.make_folds(PAIRS)
FOLD_OF = {root: f for f, fold in enumerate(FOLDS) for root in fold}
MAPS = fm.TestbedMaps(ITEM_IDX) if op.MODE != "extended" else None
TWIN_BASE = pd.read_csv(op.finetune() / "models.csv").set_index("model").base.to_dict()
_cross = {}


def designs(pair_id):
    """(suffix, propensity or None, label) per flip-strata design for this pair."""
    pair = PAIRS.loc[pair_id]
    out = []
    if pair.kind.startswith("stage"):
        v = MAPS.variants.loc[pair.child]
        out.append(("", MAPS.propensity(v.base, v.ladder), f"{v.base}, leave-ladder-out"))
    elif pair.kind in ("own fine-tune", "twin") and TWIN_BASE.get(pair.child) in fm.MAPPED_BASES:
        base = fm.MAPPED_BASES[TWIN_BASE[pair.child]]
        out.append(("", MAPS.propensity(base), f"{base}, all ladders"))
    else:
        out.append(("", None, "uniform fallback"))
    if op.MODE == "extended":
        f = FOLD_OF[pair.root]
        if f not in _cross:
            train = PAIRS[~PAIRS.root.isin(FOLDS[f])]
            D = Y[[ROW[c] for c in train.child]] - Y[[ROW[p] for p in train.parent]]
            _cross[f] = fm.cross_lineage(D)
        out.append((CROSS, _cross[f], f"cross-lineage, fold {f} training pairs"))
    return out


def interval(estimate, var):
    row = {}
    for level in LEVELS:
        half = norm.ppf(0.5 + level / 200) * np.sqrt(var)
        row[f"low_{level}"], row[f"high_{level}"] = estimate - half, estimate + half
    return row


def strata_var(values, labels, W, Nh, nh, guard):
    """sum_h W_h^2 s_h^2 / n_h (1 - n_h/N_h), s_h^2 = (SS_h + guard_h) / (n_h - 1): the brief's
    form."""
    var = 0.0
    for h in range(len(W)):
        v = values[labels == h]
        ss = ((v - v.mean()) ** 2).sum() + guard[h]
        var += W[h] ** 2 * ss / ((nh[h] - 1) * nh[h]) * (1 - nh[h] / Nh[h])
    return var


def corrected_strata(problem, drawn, W, prior):
    """corrected_change with halves alternated within strata and W_h-weighted residual means."""
    halves = []
    for take in (slice(0, None, 2), slice(1, None, 2)):
        parts = [d[take] for d in drawn]
        halves.append(
            (np.concatenate(parts), np.repeat(np.arange(len(parts)), [len(p) for p in parts]))
        )
    k = sum(len(d) for d in drawn)
    estimate, residuals, labels = 0.0, [], []
    for (fit, _), (held, held_labels) in (halves, halves[::-1]):
        p = predict_child(problem, fit, prior)
        r = problem["y_child"][held] - p[held]
        mean_r = sum(W[h] * r[held_labels == h].mean() for h in range(len(W)))
        estimate += len(held) / k * (p.mean() + mean_r)
        residuals.append(r)
        labels.append(held_labels)
    return estimate - problem["y_parent"].mean(), np.concatenate(residuals), np.concatenate(labels)


def evaluate_pair(problem, pair_id, prior, ks, seeds, more=None, allocation=None, tag=""):
    """Uniform paired and corrected rows as in run_pairs.evaluate_pair, then the flip strata's.

    more(chosen) gives (method, estimate, extra) rows for more methods on each uniform draw, added
    after the two uniform rows. allocation(W, p_h) replaces fm.strata's shares, and `tag` goes
    after the base name of each flip-strata method.
    """
    n_items = len(problem["X"])
    orders = [np.random.default_rng([seed, pair_id]).permutation(n_items) for seed in seeds]
    rows, uniform = [], {}

    def add(method, k, seed, estimate, extra):
        rows.append({"method": method, "k": k, "seed": seed, "pred_score": estimate, **extra})

    for k in ks:
        for seed, order in zip(seeds, orders, strict=True):
            chosen = order[:k]
            for method, (change, residuals) in (
                (rp.PAIRED, paired_change(problem, chosen)),
                (rp.CORRECTED, corrected_change(problem, chosen, prior)),
            ):
                extra = change_interval(change, residuals, n_items)
                uniform[method, k, seed] = (change, extra)
                add(method, k, seed, change, extra)
            if more:
                for method, estimate, extra in more(chosen):
                    add(method, k, seed, estimate, extra)

    d_full = problem["y_child"] - problem["y_parent"]
    for suffix, p, label in designs(pair_id):
        names = {(m, g): m + tag + g + suffix for m in (PS, CS) for g in ("", SHARED)}
        if p is None:  # uniform fallback: the uniform draw and interval, labelled
            for k in ks:
                for seed in seeds:
                    for m, base in ((PS, rp.PAIRED), (CS, rp.CORRECTED)):
                        change, extra = uniform[base, k, seed]
                        for g in ("", SHARED):
                            add(names[m, g], k, seed, change, {**extra, "map": label})
            continue
        labels, W, a, ph = fm.strata(p)
        if allocation is not None:
            a = allocation(W, ph)
        Nh = np.bincount(labels, minlength=len(W))
        members = [np.flatnonzero(labels == h) for h in range(len(W))]
        guards = {"": np.ones(len(W)), SHARED: W}
        no_guard = np.zeros(len(W))
        alloc = {k: fm.allocate(k, a, Nh) for k in ks}
        S2 = d_full.var(ddof=1)
        Sh2 = np.array([d_full[m].var(ddof=1) if len(m) > 1 else 0.0 for m in members])
        for seed in seeds:
            rng = np.random.default_rng([seed, pair_id, STRATA_SEED])
            perms = [rng.permutation(m) for m in members]
            for k in ks:
                nh = alloc[k]
                info = {
                    "map": label,
                    "n_strata": len(W),
                    "W_never": W[0] if (p == 0).any() else 0.0,
                }
                if nh is None:
                    for name in names.values():
                        add(name, k, seed, np.nan, info)
                    continue
                info["deff_true"] = (
                    (np.sum(W**2 * Sh2 / nh * (1 - nh / Nh)) / (S2 / k * (1 - k / n_items)))
                    if S2 > 0
                    else np.nan
                )
                drawn = [perms[h][: nh[h]] for h in range(len(W))]
                items = np.concatenate(drawn)
                drawn_labels = np.repeat(np.arange(len(W)), nh)
                d = d_full[items]
                paired = sum(W[h] * d[drawn_labels == h].mean() for h in range(len(W)))
                for m, (change, x, x_labels) in (
                    (PS, (paired, d, drawn_labels)),
                    (CS, corrected_strata(problem, drawn, W, prior)),
                ):
                    extra = {**info, "var_noguard": strata_var(x, x_labels, W, Nh, nh, no_guard)}
                    for g, guard in guards.items():
                        var = strata_var(x, x_labels, W, Nh, nh, guard)
                        add(names[m, g], k, seed, change, {**interval(change, var), **extra})
    return rows


rp.evaluate_pair = evaluate_pair


def save(records, losses, out, kind=None):
    """Write pairs.csv, predictions.csv, heldout_losses.csv and summary.csv to `out`, and print
    the summary (of `kind` only, if given)."""
    out.mkdir(parents=True, exist_ok=True)
    PAIRS.to_csv(out / "pairs.csv", index=False)
    summary = rp.summarise(records)
    records.to_csv(out / "predictions.csv", index=False)
    losses.to_csv(out / "heldout_losses.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    op.show(summary if kind is None else summary[summary.kind == kind])
    print(f"Saved to {out}", flush=True)


def main():
    print(
        f"{len(PAIRS)} pairs in {PAIRS['root'].nunique()} lineage groups; {Y.shape[1]} items",
        flush=True,
    )
    print(PAIRS.kind.value_counts().to_string(), flush=True)
    folds, ks, seeds, fit_kwargs, out = op.settings(PAIRS, "_flips")
    records, losses = rp.run_folds(
        Y,
        NAMES,
        PAIRS,
        ROOTS,
        pd.factorize(ITEMS.subject)[0],
        rp.N_DIMS,
        ks,
        seeds,
        folds,
        **fit_kwargs,
    )
    save(records, losses, out)


if __name__ == "__main__":
    main()
