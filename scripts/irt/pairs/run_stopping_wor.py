"""Without-replacement confidence sequences for the paired change.

Uniform draws are the protocol's own orders (default_rng([seed, pair_id]).permutation(N)), without
replacement. Main rule: the without-replacement hedged-capital betting CS (Waudby-Smith & Ramdas,
arXiv 2010.09686); closed-form comparison: their without-replacement empirical-Bernstein CS.
Control and fixed-k comparators: change_interval's normal interval (+1 pseudo-flip,
finite-population correction) on the same draws. Flip strata keep run_stopping.py's
with-replacement Hansen-Hurwitz draws.

Inputs: as run_flip_strata.py (the answer matrix, pairs and flip maps), through run_stopping.py.
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_stopping2/` (`stopping.csv`, `widths.csv`,
`power.csv`, `pairs.csv`); `--smoke` writes `..._stopping2_smoke/`. Overrides nothing in run_pairs.

    uv run --group irt python scripts/irt/pairs/run_stopping_wor.py <mode> [--smoke]

with <mode> one of extended, ownruns, testbed.
"""

import numpy as np
import run_stopping as sp  # builds pairs, folds and maps through run_flip_strata; no fit

fp, fm = sp.fp, sp.fm
ALPHA, DELTA, CAP, C = sp.ALPHA, sp.DELTA, sp.CAP, 0.5
FIXED = (100, 500, 1000, 2000)
WIDTH_AT = (100, 500, 1000, 2000)
SEEDS = sp.SEEDS
GRID = sp.GRID


def wor_eb_cs(u, N):
    """Without-replacement empirical-Bernstein CS for the bank mean of u in [0, 1] (running
    intersection).

    Centre sum l_i (u_i + S_{i-1}/(N-i+1)) / sum l_i N/(N-i+1); margin (log(2/alpha) + sum v_i
    psi_E(l_i)) over the same denominator; also intersected with the certain range [S_t/N, (S_t + N
    - t)/N].
    """
    paths, T = u.shape
    i = np.arange(1, T + 1)
    lam, mu_prev = sp.plug_in(u)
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
    lam_all, _ = sp.plug_in(u)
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


def run_pair(pair_id, pair):
    d = (fp.Y[fp.ROW[pair.child]] - fp.Y[fp.ROW[pair.parent]]).astype(np.float64)
    N, keys, looks = len(d), sp.pair_keys(pair, d), sp.looks_at(len(d))
    rows, widths, power = [], [], []

    def add(name, label, B, rule, cap, result):
        rows.extend(sp.stop_rows(keys, name, label, B, rule, cap, result))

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
    lo_n, hi_n = sp.normal_every(x, N)
    lo_eb, hi_eb = (2 * v - 1 for v in wor_eb_cs(u, N))
    lo_b, hi_b = wor_betting_cs(u, N, looks)
    for cap in (CAP, N):
        at = looks <= cap
        t = looks[at]
        for rule, result in (
            ("CS betting (WoR)", sp.first_stop(lo_b[:, at], hi_b[:, at], t)),
            ("CS EB (WoR)", sp.first_stop(lo_eb[:, t - 1], hi_eb[:, t - 1], t)),
            ("normal, every look", sp.first_stop(lo_n[:, t - 1], hi_n[:, t - 1], t)),
        ):
            add("uniform", "uniform", 1.0, rule, "2000" if cap == CAP else "N", result)
    for k in FIXED:
        result = sp.first_stop(lo_n[:, [k - 1]], hi_n[:, [k - 1]], np.array([k]))
        add("uniform", "uniform", 1.0, f"normal, fixed k={k}", str(k), result)
    lo_bf, hi_bf = np.full((len(SEEDS), N), np.nan), np.full((len(SEEDS), N), np.nan)
    lo_bf[:, looks - 1], hi_bf[:, looks - 1] = lo_b, hi_b  # betting: looks only
    record("uniform", "CS betting (WoR)", lo_bf, hi_bf, lo_n, hi_n)
    record("uniform", "CS EB (WoR)", lo_eb, hi_eb, lo_n, hi_n)
    curve("uniform", lo_n, hi_n)

    # flip strata: run_stopping.py's with-replacement Hansen-Hurwitz draws
    for suffix, p, label in fp.designs(pair_id):
        if p is None:
            continue
        name = "flip strata" + suffix
        u, x, B = sp.paths(d, fm.strata(p), pair_id, N)
        lo_cs, hi_cs = (2 * B * v - B for v in sp.eb_cs(u))
        lo_s, hi_s = sp.normal_every(x)
        at = looks[looks <= CAP]
        for cap in (CAP, N):
            a2 = looks[looks <= cap]
            tag = "2000" if cap == CAP else "N"
            result = sp.first_stop(lo_cs[:, a2 - 1], hi_cs[:, a2 - 1], a2)
            add(name, label, B, "CS PrPl-EB (WR)", tag, result)
            result = sp.first_stop(lo_s[:, a2 - 1], hi_s[:, a2 - 1], a2)
            add(name, label, B, "normal, every look (WR)", tag, result)
        lo_sb, hi_sb = sp.betting_cs(u[:, :CAP], B, at)
        add(name, label, B, "CS betting (WR)", "2000", sp.first_stop(lo_sb, hi_sb, at))
        for k in FIXED:
            result = sp.first_stop(lo_s[:, [k - 1]], hi_s[:, [k - 1]], np.array([k]))
            add(name, label, B, f"normal, fixed k={k} (WR)", str(k), result)
        lo_bf, hi_bf = np.full((len(SEEDS), N), np.nan), np.full((len(SEEDS), N), np.nan)
        lo_bf[:, at - 1], hi_bf[:, at - 1] = lo_sb, hi_sb
        record(name, "CS betting (WR)", lo_bf, hi_bf, lo_s, hi_s)
        record(name, "CS PrPl-EB (WR)", lo_cs, hi_cs, lo_s, hi_s)
        curve(name, lo_s, hi_s)
    return {"stopping": rows, "widths": widths, "power": power}


def covered(r):
    """Interval holds the true change, to 1e-9 (point bounds at N)."""
    return (r.low <= r.true_change + 1e-9) & (r.true_change - 1e-9 <= r.high)


def main():
    sp.run(run_pair, "_stopping2", covered, every_pair=True)


if __name__ == "__main__":
    main()
