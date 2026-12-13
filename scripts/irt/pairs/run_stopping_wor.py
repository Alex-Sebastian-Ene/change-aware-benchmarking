"""Without-replacement confidence sequences for the paired change.

Uniform draws are the protocol's own orders (default_rng([seed, pair_id]).permutation(N)), without
replacement. Main rule: the without-replacement hedged-capital betting CS (Waudby-Smith & Ramdas,
arXiv 2010.09686); closed-form comparison: their without-replacement empirical-Bernstein CS.
Control and fixed-k comparators: change_interval's normal interval (+1 pseudo-flip,
finite-population correction) on the same draws. Flip strata use with-replacement Hansen-Hurwitz
draws with the with-replacement PrPl-EB and betting CSs (Waudby-Smith & Ramdas 2023).

Inputs: as run_flip_strata.py (the answer matrix, pairs and flip maps; no IRT fit).
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_stopping2/` (`stopping.csv`, `widths.csv`,
`power.csv`, `pairs.csv`); `--smoke` writes `..._stopping2_smoke/`. Overrides nothing in run_pairs.

    uv run --group irt python scripts/irt/pairs/run_stopping_wor.py <mode> [--smoke]

with <mode> one of extended, ownruns, testbed.
"""

import time

import numpy as np
import pandas as pd
import run_flip_strata as fp  # builds pairs, folds and maps; no fit
from scipy.stats import norm

fm, op = fp.fm, fp.op
ALPHA, DELTA, BATCH, CAP, C = 0.05, 0.01, 25, 2000, 0.5
FIXED = (100, 500, 1000, 2000)
WIDTH_AT = (100, 500, 1000, 2000)
SEEDS = range(20)
Z = norm.ppf(1 - ALPHA / 2)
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


def plug_in(x):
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
    return np.sqrt(2 * np.log(2 / ALPHA) / (sig2_prev * t * np.log1p(t))), mu_prev


def eb_cs(x):
    """Running-intersection PrPl-EB confidence sequence for the mean of x in [0, 1].

    x (paths, T). Waudby-Smith & Ramdas (2023), Theorem 2, two-sided, with plug_in's bets
    truncated at C.
    """
    lam, mu_prev = plug_in(x)
    lam = np.minimum(lam, C)
    psi = (-np.log1p(-lam) - lam) / 4
    total = np.cumsum(lam, 1)
    centre = np.cumsum(lam * x, 1) / total
    margin = (np.log(2 / ALPHA) + np.cumsum(4 * (x - mu_prev) ** 2 * psi, 1)) / total
    low = np.maximum.accumulate(np.clip(centre - margin, 0, 1), 1)
    high = np.minimum.accumulate(np.clip(centre + margin, 0, 1), 1)
    return low, high


def betting_cs(u, B, looks):
    """Hedged-capital betting CS (Waudby-Smith & Ramdas 2023, Theorem 3) on the change grid GRID.

    u (paths, T) in [0, 1]; m = (change + B) / 2B. Bets lambda_t = sqrt(2 log(2/alpha) /
    (sigma_{t-1}^2 t log(1 + t))) truncated at C/m (K+) and C/(1 - m) (K-); m is excluded once
    (K+ + K-)/2 reaches 1/alpha (running intersection). Bounds at the looks are the hull of the
    grid points still in, widened by one grid step (conservative).
    """
    paths = len(u)
    lam, _ = plug_in(u)
    m = (GRID + B) / (2 * B)
    lows, highs = np.full((paths, len(looks)), np.nan), np.full((paths, len(looks)), np.nan)
    for s in range(paths):
        dev = u[s][:, None] - m[None, :]
        plus = np.cumsum(np.log1p(np.minimum(lam[s][:, None], C / m) * dev), 0)
        minus = np.cumsum(np.log1p(-np.minimum(lam[s][:, None], C / (1 - m)) * dev), 0)
        out = np.logical_or.accumulate(
            np.logaddexp(plus, minus) + np.log(0.5) >= np.log(1 / ALPHA), 0
        )
        keep = ~out[looks - 1]
        some = keep.any(1)
        first = keep.argmax(1)
        last = len(GRID) - 1 - keep[:, ::-1].argmax(1)
        lows[s] = np.where(some, GRID[np.maximum(first - 1, 0)], np.nan)
        highs[s] = np.where(some, GRID[np.minimum(last + 1, len(GRID) - 1)], np.nan)
    return lows, highs


def wor_eb_cs(u, N):
    """Without-replacement empirical-Bernstein CS for the bank mean of u in [0, 1] (running
    intersection).

    Centre sum l_i (u_i + S_{i-1}/(N-i+1)) / sum l_i N/(N-i+1); margin (log(2/alpha) + sum v_i
    psi_E(l_i)) over the same denominator; also intersected with the certain range [S_t/N, (S_t + N
    - t)/N].
    """
    paths, T = u.shape
    i = np.arange(1, T + 1)
    lam, mu_prev = plug_in(u)
    lam = np.minimum(lam, C)
    S = np.cumsum(u, 1)
    S_prev = np.hstack([np.zeros((paths, 1)), S[:, :-1]])
    a = u + S_prev / (N - i + 1)
    w = N / (N - i + 1)
    psi = (-np.log1p(-lam) - lam) / 4
    denom = np.cumsum(lam * w, 1)
    centre = np.cumsum(lam * a, 1) / denom
    margin = (np.log(2 / ALPHA) + np.cumsum(4 * (u - mu_prev) ** 2 * psi, 1)) / denom
    low = np.maximum(centre - margin, S / N)
    high = np.minimum(centre + margin, (S + N - i) / N)
    return np.maximum.accumulate(np.clip(low, 0, 1), 1), np.minimum.accumulate(
        np.clip(high, 0, 1), 1
    )


def wor_betting_cs(u, N, looks, block=250):
    """Without-replacement hedged-capital betting CS on the change grid (B = 1), bounds at the
    looks.

    mu_i(m) = (N m - S_{i-1}) / (N - i + 1); bets truncated at c/mu_i(m) and c/(1 - mu_i(m)); a grid
    point m is out once (K+ + K-)/2 >= 1/alpha (running intersection) or once it leaves the certain
    range [S_t/N, (S_t + N - t)/N], which is nested, so every point still in has had mu_i(m) in [0,
    1] throughout. Bounds: the hull of the points still in, widened by one grid step, intersected
    with the certain range; where no grid point is left (the range has fallen between two points)
    the certain range. Points that are out are dropped as the path goes, in blocks of `block` draws.
    """
    paths, T = u.shape
    lam_all, _ = plug_in(u)
    mG = (GRID + 1) / 2
    lows, highs = np.full((paths, len(looks)), np.nan), np.full((paths, len(looks)), np.nan)
    for s in range(paths):
        S = np.cumsum(u[s])
        S_prev = S - u[s]
        active = np.arange(len(GRID))
        plus, minus = np.zeros(len(GRID)), np.zeros(len(GRID))
        for b0 in range(0, T, block):
            b1 = min(b0 + block, T)
            at = (looks > b0) & (looks <= b1)
            i = np.arange(b0 + 1, b1 + 1)[:, None]
            if active.size:
                m = mG[active][None, :]
                mu = np.clip((N * m - S_prev[b0:b1, None]) / (N - i + 1), 1e-12, 1 - 1e-12)
                lam = lam_all[s, b0:b1, None]
                dev = u[s, b0:b1, None] - mu
                kp = plus[active] + np.cumsum(np.log1p(np.minimum(lam, C / mu) * dev), 0)
                km = minus[active] + np.cumsum(np.log1p(-np.minimum(lam, C / (1 - mu)) * dev), 0)
                inside = (N * m >= S[b0:b1, None] - 1e-9) & (N * m <= S[b0:b1, None] + N - i + 1e-9)
                out = ~inside | (np.logaddexp(kp, km) + np.log(0.5) >= np.log(1 / ALPHA))
                out = np.logical_or.accumulate(out, 0)
                for j, t in zip(np.flatnonzero(at), looks[at], strict=True):
                    kept = active[~out[t - 1 - b0]]
                    if kept.size:
                        lows[s, j] = GRID[max(kept[0] - 1, 0)]
                        highs[s, j] = GRID[min(kept[-1] + 1, len(GRID) - 1)]
                plus[active], minus[active] = kp[-1], km[-1]
                active = active[~out[-1]]
            # intersect with the certain range; where no grid point is left, the certain range
            # itself
            t = looks[at]
            lo_r, hi_r = 2 * S[t - 1] / N - 1, 2 * (S[t - 1] + N - t) / N - 1
            j = np.flatnonzero(at)
            none = np.isnan(lows[s, j])
            lows[s, j] = np.where(none, lo_r, np.maximum(lows[s, j], lo_r))
            highs[s, j] = np.where(none, hi_r, np.minimum(highs[s, j], hi_r))
    return lows, highs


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
        changed[rows, stop],
        "changed",
        np.where(within[rows, stop], "within \u03b4", "inconclusive"),
    )
    return looks[stop], verdict, lo[rows, stop], hi[rows, stop]


def strata_paths(d, design, pair_id, T):
    """With-replacement Hansen-Hurwitz draws from the flip strata, for every seed: (values in
    [0, 1] for the CS, values on the change scale, their range B)."""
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


def run_pair(pair_id, pair):
    d = (fp.Y[fp.ROW[pair.child]] - fp.Y[fp.ROW[pair.parent]]).astype(np.float64)
    N = len(d)
    keys = {
        "split": fp.FOLD_OF[pair.root],
        "model_id": pair.child,
        "parent": pair.parent,
        "root": pair.root,
        "kind": pair.kind,
        "true_change": d.mean(),
        "flip_rate": (d != 0).mean(),
        "n_items": N,
    }
    looks = np.r_[np.arange(BATCH, N + 1, BATCH), [N] if N % BATCH else []].astype(int)
    rows, widths, power = [], [], []

    def add(name, label, B, rule, cap, result):
        fixed = {**keys, "design": name, "map": label, "B": B}
        for s, values in enumerate(zip(*result, strict=True)):
            stop = dict(zip(("n_used", "verdict", "low", "high"), values, strict=True))
            rows.append({**fixed, "seed": s, "rule": rule, "cap": cap, **stop})

    def record(name, rule, lo, hi, lo_n, hi_n):
        for n in WIDTH_AT:
            widths.append(
                {
                    **keys,
                    "design": name,
                    "rule": rule,
                    "n": n,
                    "cs_width": np.nanmean(hi[:, n - 1] - lo[:, n - 1]),
                    "normal_width": np.mean(hi_n[:, n - 1] - lo_n[:, n - 1]),
                }
            )

    def curve(name, lo_n, hi_n):
        at = looks[looks <= CAP]
        lo, hi = lo_n[:, at - 1], hi_n[:, at - 1]
        changed = ((lo > DELTA) | (hi < -DELTA)).mean(0)
        within = ((lo >= -DELTA) & (hi <= DELTA)).mean(0)
        for k, c, w in zip(at, changed, within, strict=True):
            power.append({**keys, "design": name, "k": k, "share_changed": c, "share_within": w})

    # uniform, without replacement, the protocol's orders
    x = np.stack([d[np.random.default_rng([s, pair_id]).permutation(N)] for s in SEEDS])
    u = (x + 1) / 2
    lo_n, hi_n = normal_every(x, N)
    lo_eb, hi_eb = (2 * v - 1 for v in wor_eb_cs(u, N))
    lo_b, hi_b = wor_betting_cs(u, N, looks)
    for cap in (CAP, N):
        at = looks <= cap
        t = looks[at]
        for rule, result in (
            ("CS betting (WoR)", first_stop(lo_b[:, at], hi_b[:, at], t)),
            ("CS EB (WoR)", first_stop(lo_eb[:, t - 1], hi_eb[:, t - 1], t)),
            ("normal, every look", first_stop(lo_n[:, t - 1], hi_n[:, t - 1], t)),
        ):
            add("uniform", "uniform", 1.0, rule, "2000" if cap == CAP else "N", result)
    for k in FIXED:
        result = first_stop(lo_n[:, [k - 1]], hi_n[:, [k - 1]], np.array([k]))
        add("uniform", "uniform", 1.0, f"normal, fixed k={k}", str(k), result)
    lo_bf, hi_bf = np.full((len(SEEDS), N), np.nan), np.full((len(SEEDS), N), np.nan)
    lo_bf[:, looks - 1], hi_bf[:, looks - 1] = lo_b, hi_b  # betting: looks only
    record("uniform", "CS betting (WoR)", lo_bf, hi_bf, lo_n, hi_n)
    record("uniform", "CS EB (WoR)", lo_eb, hi_eb, lo_n, hi_n)
    curve("uniform", lo_n, hi_n)

    # flip strata: with-replacement Hansen-Hurwitz draws
    for suffix, p, label in fp.designs(pair_id):
        if p is None:
            continue
        name = "flip strata" + suffix
        u, x, B = strata_paths(d, fm.strata(p), pair_id, N)
        lo_cs, hi_cs = (2 * B * v - B for v in eb_cs(u))
        lo_s, hi_s = normal_every(x)
        at = looks[looks <= CAP]
        for cap in (CAP, N):
            a2 = looks[looks <= cap]
            tag = "2000" if cap == CAP else "N"
            result = first_stop(lo_cs[:, a2 - 1], hi_cs[:, a2 - 1], a2)
            add(name, label, B, "CS PrPl-EB (WR)", tag, result)
            result = first_stop(lo_s[:, a2 - 1], hi_s[:, a2 - 1], a2)
            add(name, label, B, "normal, every look (WR)", tag, result)
        lo_sb, hi_sb = betting_cs(u[:, :CAP], B, at)
        add(name, label, B, "CS betting (WR)", "2000", first_stop(lo_sb, hi_sb, at))
        for k in FIXED:
            result = first_stop(lo_s[:, [k - 1]], hi_s[:, [k - 1]], np.array([k]))
            add(name, label, B, f"normal, fixed k={k} (WR)", str(k), result)
        lo_bf, hi_bf = np.full((len(SEEDS), N), np.nan), np.full((len(SEEDS), N), np.nan)
        lo_bf[:, at - 1], hi_bf[:, at - 1] = lo_sb, hi_sb
        record(name, "CS betting (WR)", lo_bf, hi_bf, lo_s, hi_s)
        record(name, "CS PrPl-EB (WR)", lo_cs, hi_cs, lo_s, hi_s)
        curve(name, lo_s, hi_s)
    return {"stopping": rows, "widths": widths, "power": power}


def main():
    """Run every pair (three per kind with --smoke), save the tables and print mean stop and
    coverage per design and rule at the 2,000 cap. A row is covered if its interval holds the true
    change to 1e-9 (the bounds are points at N)."""
    pairs = fp.PAIRS.groupby("kind").head(3) if op.SMOKE else fp.PAIRS
    out = op.run_folder(op.MODE, "_stopping2" + ("_smoke" if op.SMOKE else ""))
    out.mkdir(parents=True, exist_ok=True)
    start, tables = time.time(), {"stopping": [], "widths": [], "power": []}
    for i, (pair_id, pair) in enumerate(pairs.iterrows()):
        for name, rows in run_pair(pair_id, pair).items():
            tables[name].extend(rows)
        if (i + 1) % 50 == 0 or op.SMOKE:
            print(f"  {i + 1} pairs, {(time.time() - start) / 60:.1f} min", flush=True)
    r = pd.DataFrame(tables.pop("stopping"))
    r["covered"] = (r.low <= r.true_change + 1e-9) & (r.true_change - 1e-9 <= r.high)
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


if __name__ == "__main__":
    main()
