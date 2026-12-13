"""Sequential stopping for the paired change with an empirical-Bernstein confidence sequence
and with-replacement draws.

Uses run_flip_strata's pairs, folds and maps (no IRT fit); run_stopping_wor.py imports this
module for its bets, grid, draws and pair loop.

Inputs: as run_flip_strata.py (the answer matrix, pairs and flip maps).
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_stopping/stopping.csv`; `--smoke` writes
`..._stopping_smoke/`. Overrides nothing in run_pairs.

    uv run --group irt python scripts/irt/pairs/run_stopping.py extended|ownruns|testbed [--smoke]
"""

import time

import numpy as np
import pandas as pd
import run_flip_strata as fp  # builds pairs, folds and maps; no fit
from scipy.stats import norm

fm, op = fp.fm, fp.op
ALPHA, DELTA, BATCH, CAP, FIXED = 0.05, 0.01, 25, 2000, (100, 500, 1000)
SEEDS = range(20)
Z = norm.ppf(1 - ALPHA / 2)


def plug_in(x, alpha=ALPHA):
    """Predictable plug-in bets lambda_t (uncapped) and mu_hat_{t-1}, per path.

    x (paths, T) in [0, 1]. Waudby-Smith & Ramdas (2023): mu_hat and sigma_hat^2 start at 1/2 and
    1/4, lambda_t = sqrt(2 log(2/alpha) / (sigma_{t-1}^2 t log(1 + t))).
    """
    paths, T = x.shape
    t = np.arange(1, T + 1)
    mu = (0.5 + np.cumsum(x, 1)) / (t + 1)
    mu_prev = np.hstack([np.full((paths, 1), 0.5), mu[:, :-1]])
    sig2 = (0.25 + np.cumsum((x - mu) ** 2, 1)) / (t + 1)
    sig2_prev = np.hstack([np.full((paths, 1), 0.25), sig2[:, :-1]])
    return np.sqrt(2 * np.log(2 / alpha) / (sig2_prev * t * np.log1p(t))), mu_prev


def eb_cs(x, alpha=ALPHA, c=0.5):
    """Running-intersection PrPl-EB confidence sequence for the mean of x in [0, 1].

    x (paths, T). Waudby-Smith & Ramdas (2023), Theorem 2, two-sided, with plug_in's bets
    truncated at c.
    """
    lam, mu_prev = plug_in(x, alpha)
    lam = np.minimum(lam, c)
    psi = (-np.log1p(-lam) - lam) / 4
    total = np.cumsum(lam, 1)
    centre = np.cumsum(lam * x, 1) / total
    margin = (np.log(2 / alpha) + np.cumsum(4 * (x - mu_prev) ** 2 * psi, 1)) / total
    low = np.maximum.accumulate(np.clip(centre - margin, 0, 1), 1)
    high = np.minimum.accumulate(np.clip(centre + margin, 0, 1), 1)
    return low, high


def normal_every(x, N=None):
    """change_interval's normal 95% interval (+1 pseudo-flip) after every draw; with N, also the
    finite-population correction."""
    t = np.arange(1, x.shape[1] + 1)
    mean = np.cumsum(x, 1) / t
    ss = np.maximum(np.cumsum(x**2, 1) - t * mean**2, 0)
    fpc = 1 if N is None else 1 - t / N
    half = Z * np.sqrt((ss + 1) * fpc) / (t + 2)
    return mean - half, mean + half


def first_stop(lo, hi, looks):
    """(n used, verdict, low, high) per path; lo, hi (paths, len(looks)) are the intervals at the
    looks."""
    changed, within = (lo > DELTA) | (hi < -DELTA), (lo >= -DELTA) & (hi <= DELTA)
    done = changed | within
    stop = np.where(done.any(1), done.argmax(1), len(looks) - 1)
    rows = np.arange(len(lo))
    verdict = np.where(
        changed[rows, stop], "changed", np.where(within[rows, stop], "within \u03b4", "inconclusive")
    )
    return looks[stop], verdict, lo[rows, stop], hi[rows, stop]


GRID = np.round(
    np.unique(
        np.r_[
            np.arange(-0.7, -0.05, 0.005),
            np.arange(-0.05, 0.0505, 0.001),
            np.arange(0.055, 0.7005, 0.005),
        ]
    ),
    6,
)


def betting_cs(u, B, looks, alpha=ALPHA, c=0.5):
    """Hedged-capital betting CS (Waudby-Smith & Ramdas 2023, Theorem 3) on the change grid GRID.

    u (paths, T) in [0, 1]; m = (change + B) / 2B. Bets lambda_t = sqrt(2 log(2/alpha) /
    (sigma_{t-1}^2 t log(1 + t))) truncated at c/m (K+) and c/(1 - m) (K-); m is excluded once
    (K+ + K-)/2 reaches 1/alpha (running intersection). Bounds at the looks are the hull of the
    grid points still in, widened by one grid step (conservative).
    """
    paths = len(u)
    lam, _ = plug_in(u, alpha)
    m = (GRID + B) / (2 * B)
    lows, highs = np.full((paths, len(looks)), np.nan), np.full((paths, len(looks)), np.nan)
    for s in range(paths):
        dev = u[s][:, None] - m[None, :]
        plus = np.cumsum(np.log1p(np.minimum(lam[s][:, None], c / m) * dev), 0)
        minus = np.cumsum(np.log1p(-np.minimum(lam[s][:, None], c / (1 - m)) * dev), 0)
        out = np.logical_or.accumulate(
            np.logaddexp(plus, minus) + np.log(0.5) >= np.log(1 / alpha), 0
        )
        keep = ~out[looks - 1]
        some = keep.any(1)
        first = keep.argmax(1)
        last = len(GRID) - 1 - keep[:, ::-1].argmax(1)
        lows[s] = np.where(some, GRID[np.maximum(first - 1, 0)], np.nan)
        highs[s] = np.where(some, GRID[np.minimum(last + 1, len(GRID) - 1)], np.nan)
    return lows, highs


def paths(d, design, pair_id, T):
    """(values in [0,1] for the CS, values on the change scale, map back) for every seed."""
    if design is None:
        x = np.stack(
            [d[np.random.default_rng([s, pair_id, 31]).integers(len(d), size=T)] for s in SEEDS]
        )
        return (x + 1) / 2, x, 1.0
    labels, W, a, _ = design
    Nh = np.bincount(labels, minlength=len(W))
    order = np.argsort(labels, kind="stable")
    offset = np.r_[0, np.cumsum(Nh)[:-1]]
    scale = W / a
    B = scale.max()
    xs = []
    for s in SEEDS:
        rng = np.random.default_rng([s, pair_id, 32])
        h = rng.choice(len(W), size=T, p=a)
        item = order[offset[h] + (rng.random(T) * Nh[h]).astype(int)]
        xs.append(scale[h] * d[item])
    x = np.stack(xs)
    return (x + B) / (2 * B), x, B


def pair_keys(pair, d):
    """Columns that identify a pair and its true change, from its answer differences d."""
    return {
        "split": fp.FOLD_OF[pair.root],
        "model_id": pair.child,
        "parent": pair.parent,
        "root": pair.root,
        "kind": pair.kind,
        "true_change": d.mean(),
        "flip_rate": (d != 0).mean(),
        "n_items": len(d),
    }


def looks_at(N):
    """Every BATCH-th draw, and the last."""
    return np.r_[np.arange(BATCH, N + 1, BATCH), [N] if N % BATCH else []].astype(int)


def stop_rows(keys, design, label, B, rule, cap, result):
    """One row per seed from first_stop's (n used, verdict, low, high)."""
    fixed = {**keys, "design": design, "map": label, "B": B}
    columns = ("n_used", "verdict", "low", "high")
    return [
        {**fixed, "seed": s, "rule": rule, "cap": cap, **dict(zip(columns, values, strict=True))}
        for s, values in enumerate(zip(*result, strict=True))
    ]


def run_pair(pair_id, pair):
    d = fp.Y[fp.ROW[pair.child]] - fp.Y[fp.ROW[pair.parent]]
    N, keys, looks = len(d), pair_keys(pair, d), looks_at(len(d))
    designs = [("uniform", None, "uniform")]
    for suffix, p, label in fp.designs(pair_id):
        if p is not None:
            designs.append(("flip strata" + suffix, fm.strata(p), label))
    rows = []
    for name, design, label in designs:
        u, x, B = paths(d, design, pair_id, N)
        lo_cs, hi_cs = (2 * B * v - B for v in eb_cs(u))
        lo_n, hi_n = normal_every(x)
        for rule, (lo, hi) in (
            ("CS (PrPl-EB)", (lo_cs, hi_cs)),
            ("normal, every look", (lo_n, hi_n)),
        ):
            for cap in (CAP, N):
                at = looks[looks <= cap]
                result = first_stop(lo[:, at - 1], hi[:, at - 1], at)
                rows += stop_rows(keys, name, label, B, rule, "2000" if cap == CAP else "N", result)
        at = looks[looks <= CAP]
        result = first_stop(*betting_cs(u[:, :CAP], B, at), at)
        rows += stop_rows(keys, name, label, B, "CS (betting)", "2000", result)
        for k in FIXED:
            result = first_stop(lo_n[:, [k - 1]], hi_n[:, [k - 1]], np.array([k]))
            rows += stop_rows(keys, name, label, B, f"normal, fixed k={k}", str(k), result)
    return {"stopping": rows}


def run(run_pair, suffix, covered, every_pair=False):
    """Run run_pair on the pairs (three per kind with --smoke) and save its tables.

    run_pair(pair_id, pair) gives {table name: rows}, each saved as `<name>.csv`, and
    covered(stopping) flags the rows whose interval holds the true change. Prints progress every
    50 pairs (every pair in a smoke run if `every_pair`), then mean stop and coverage per design
    and rule at the 2000 cap.
    """
    pairs = fp.PAIRS.groupby("kind").head(3) if op.SMOKE else fp.PAIRS
    out = op.run_folder(op.MODE, suffix + ("_smoke" if op.SMOKE else ""))
    out.mkdir(parents=True, exist_ok=True)
    start, tables = time.time(), {}
    for i, (pair_id, pair) in enumerate(pairs.iterrows()):
        for name, rows in run_pair(pair_id, pair).items():
            tables.setdefault(name, []).extend(rows)
        if (i + 1) % 50 == 0 or (every_pair and op.SMOKE):
            print(f"  {i + 1} pairs, {(time.time() - start) / 60:.1f} min", flush=True)
    r = pd.DataFrame(tables.pop("stopping"))
    r["covered"] = covered(r)
    r.to_csv(out / "stopping.csv", index=False)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    fp.PAIRS.to_csv(out / "pairs.csv", index=False)
    g = r[r.rule.str.startswith(("CS", "normal, every")) & (r.cap == "2000")]
    print(
        g.groupby(["design", "rule"])
        .agg(n=("n_used", "mean"), covered=("covered", "mean"))
        .round(3)
    )
    print(f"Saved to {out}", flush=True)


def main():
    run(run_pair, "_stopping", lambda r: r.true_change.between(r.low, r.high))


if __name__ == "__main__":
    main()
