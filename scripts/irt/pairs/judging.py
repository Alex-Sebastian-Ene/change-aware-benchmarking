"""Judging rules and tables shared by the pair-study read-outs (`readout_*.py`, `power_*.py`).

A helper module, imported by those scripts; it writes nothing. It also holds the steps that the
stopping read-outs and the power checks share.

- Win rule: a t-interval over unit means (folds unless stated) of the abs-error difference
  between a method and a baseline on the same rows; the method wins when it lies below 0.
- Coverage fails under 93% for the 95% interval or under 77% for the 80% one.
- False alarm: |true change| <= delta and a 95% interval entirely outside +/-delta. Detection: a 95%
  interval that clears +/-delta on the side of the true change.
"""

import flip_maps
import numpy as np
import pandas as pd
from locations import run_folder
from scipy import stats

DELTA = 0.01
Z95 = 1.959964
PAIR = ["model_id", "parent"]
STAGES = [f"stage {s}" for s in range(1, 5)]
N_ITEMS = {"extended": 14042, "ownruns": 14036, "testbed": 12878}  # protocol items per mode


def subsets(mode, kind, ownruns, extended=None, efficbench=None):
    """Row masks by subset name, from each row's pair kind `kind`.

    `ownruns` and `extended` map a name to a pair kind or a mask; `extended` defaults to the
    fine-tuned pairs and all 97. The test bed has each stage, all stages and, when `efficbench`
    names it, the efficbench fine-tuned pairs.
    """
    if mode == "extended":
        spec = extended or {"fine-tuned": "fine-tuned", "all (97)": kind.notna()}
    elif mode == "ownruns":
        spec = ownruns
    else:
        spec = {s: s for s in STAGES} | {"all stages": kind.str.startswith("stage")}
        if efficbench:
            spec[efficbench] = "fine-tuned"
    return {name: kind == v if isinstance(v, str) else v for name, v in spec.items()}


def win_units(r, mode):
    """The win rule's units: folds, then our fine-tuning runs (ownruns) or the test-bed chains
    (testbed), which are added to `r` as `run` or `chain`."""
    out = [("split", "fold means (logged rule)")]
    if mode == "ownruns":
        r["run"] = r.model_id.str.replace("-twin", "").str.rsplit("-step", n=1).str[0]
        out.append(("run", "fine-tuning-run means (supplementary)"))
    if mode == "testbed":
        r["chain"] = r.model_id.str.rsplit("-", n=1).str[0]
        out.append(("chain", "chain means (supplementary)"))
    return out


def t_interval(rows, method, baseline, unit="split", by=("model_id",), dropna=True):
    """Mean and 95% t-interval over units of the abs-error difference between `method` and
    `baseline` on the same split, seed and pair, and the number of units. Differences are
    averaged within unit and `by`, then within unit. Rows without a baseline are dropped when
    `dropna`; otherwise a unit with none still counts."""
    keys = ["split", "seed", *PAIR]
    a = rows[rows.method == method].set_index(keys)
    b = rows[rows.method == baseline].set_index(keys).abs_error
    d = (a.abs_error - b.reindex(a.index)).rename("d").to_frame()
    if unit not in keys:
        d[unit] = a[unit]
    if dropna:
        d = d.dropna(subset=["d"])
    means = d.reset_index().groupby([unit, *by]).d.mean().groupby(unit).mean()
    n = len(means)
    if n < 2:
        return means.mean(), np.nan, np.nan, n
    half = stats.t.ppf(0.975, n - 1) * means.std(ddof=1) / np.sqrt(n)
    return means.mean(), means.mean() - half, means.mean() + half, n


def verdict(lo, hi, n):
    """wins (interval below 0), loses (above 0), no, or df<1 for fewer than two units."""
    return "wins" if hi < 0 else ("loses" if lo > 0 else ("no" if n > 1 else "df<1"))


def add_intervals(df, levels=(80, 95)):
    """Add `width_<level>` and `cov_<level>` (the interval covers the true change; NaN without an
    interval) for each level."""
    for level in levels:
        low, high = df[f"low_{level}"], df[f"high_{level}"]
        df[f"width_{level}"] = high - low
        df[f"cov_{level}"] = df.true_score.between(low, high).where(low.notna())


def bias_table(sub, methods, fail="fail", widths=(95,), estimated=False):
    """Per method: pairs, mean signed and absolute error, coverage, the median over pairs of the
    mean width (errors and widths in points), and FAIL for under-coverage.

    Pairs counts the pairs with an estimate when `estimated`, otherwise every pair in `sub`.
    """
    g = sub.groupby("method")
    if estimated:
        pairs = g.apply(lambda d: d[d.pred_score.notna()].groupby(PAIR).ngroups)
    else:
        pairs = g.model_id.nunique()
    width = sub.groupby(["method", *PAIR])[[f"width_{w}" for w in widths]].mean()
    t = pd.DataFrame(
        {
            "pairs": pairs,
            "signed": g.signed_error.mean() * 100,
            "abs": g.abs_error.mean() * 100,
            "cov80": g.cov_80.mean(),
            "cov95": g.cov_95.mean(),
            **{f"med_w{w}": width[f"width_{w}"].groupby("method").median() * 100 for w in widths},
        }
    ).reindex(methods)
    t[fail] = np.where((t.cov95 < 0.93) | (t.cov80 < 0.77), "FAIL", "")
    return t.round(3)


def detected(true, low, high, delta=DELTA):
    """Whether each 95% interval clears +/-delta on the side of the true change."""
    return ((true > delta) & (low > delta)) | ((true < -delta) & (high < -delta))


def band(true):
    """Band of |true change| in points; NaN at 1 point or less."""
    return pd.cut(true.abs() * 100, [1, 2, 5, 10, 100], labels=["1-2", "2-5", "5-10", ">10"])


def print_detection(r, masks, methods):
    """Per subset: the share of rows (%) with `hit` by k (100, 500), band and method, and the
    pairs per band."""
    for name, mask in masks.items():
        sub = r[mask & r.band.notna() & r.k.isin([100, 500])]
        if sub.empty:
            continue
        t = (100 * sub.groupby(["k", "band", "method"], observed=True).hit.mean()).round(0)
        t = t.unstack("method").reindex(columns=methods)
        n = sub.drop_duplicates(PAIR).groupby("band", observed=True).size()
        print(f"--- {name} (pairs per band {n.to_dict()})\n{t.to_string()}")


def null_rows(df, delta=DELTA):
    """Rows with |true change| <= delta and a 95% interval, with `alarm` (the interval lies
    entirely outside +/-delta) and `within` (entirely inside)."""
    null = df[(df.true_score.abs() <= delta) & df.low_95.notna()].copy()
    null["alarm"] = (null.low_95 > delta) | (null.high_95 < -delta)
    null["within"] = (null.low_95 >= -delta) & (null.high_95 <= delta)
    return null


def print_false_alarms(null, masks, methods, line, skip_empty=True):
    """For each subset with null rows, its number of null pairs, then `line` per method, filled
    with method, alarms, rows, rate, flagged (pairs with any alarm), pairs and within."""
    for name, mask in masks.items():
        sub = null[mask[null.index]]
        if sub.empty:
            continue
        print(f"--- {name}: {sub.groupby(PAIR).ngroups} null pairs")
        for method in methods:
            g = sub[sub.method == method]
            if g.empty and skip_empty:
                continue
            per_pair = g.groupby(PAIR).alarm.mean()
            print(
                line.format(
                    method=method,
                    alarms=g.alarm.sum(),
                    rows=len(g),
                    rate=g.alarm.mean(),
                    flagged=int((per_pair > 0).sum()),
                    pairs=len(per_pair),
                    within=g.within.mean(),
                )
            )


def width_noguard(r, mode, uniform):
    """95% width without any guard: from `var_noguard`, and for the `uniform` methods' rows from
    their interval. change_interval's half-width there is z sqrt((SS + 1)(1 - k/N)) / (k + 2),
    with SS the draws' sum of squared deviations: solve for SS, then
    s^2/k (1 - k/N) = SS / (k (k - 1)) (1 - k/N) on the same draws."""
    width = 2 * Z95 * np.sqrt(r.var_noguard)
    u = r.method.isin(uniform)
    fpc = 1 - r.k / N_ITEMS[mode]
    ss = (r.width_95 / 2 * (r.k + 2) / stats.norm.ppf(0.975)) ** 2 / fpc - 1
    width.loc[u] = 2 * Z95 * np.sqrt((ss.clip(lower=0) / (r.k * (r.k - 1)) * fpc)[u])
    return width


# ---------------------------------------------------------------- sequential stopping
STOP_BANDS = ["<=1", "1-2", "2-5", "5-10", ">10"]


def stop_band(true):
    """Band of |true change| in points."""
    return pd.cut(true.abs() * 100, [-1, 1, 2, 5, 10, 100], labels=STOP_BANDS)


def read_stopping(folder, mode):
    """A stopping run's `stopping.csv`, with band, `rule|cap` and whether the pair has flip
    strata; prints the run's pairs and designs."""
    r = pd.read_csv(folder / "stopping.csv", low_memory=False)
    r["band"] = stop_band(r.true_change)
    r["rule_cap"] = r.rule + "|" + r.cap
    mapped = r[r.design != "uniform"].groupby(PAIR).design.first()
    r = r.merge(mapped.rename("strata_design").reset_index(), on=PAIR, how="left")
    r["mapped"] = r.strata_design.notna()
    print(
        f"##### {mode}: {r.groupby(PAIR).ngroups} pairs, designs "
        f"{r.design.value_counts().to_dict()}"
    )
    return r


def _share(g, value):
    return g.verdict.apply(lambda v: (v == value).mean())


def stopping_tables(name, sub, order):
    """Print a subset's decision table and by-band table, rules and caps in `order`."""
    pairs = sub.drop_duplicates(PAIR)
    print(
        f"\n=================== {name}: {len(pairs)} pairs, bands "
        f"{pairs.band.value_counts().sort_index().to_dict()}"
    )
    rows = pd.MultiIndex.from_product([sorted(sub.design.unique(), reverse=True), order])
    g = sub.groupby(["design", "rule_cap"])
    t = pd.DataFrame(
        {
            "pairs": g.model_id.nunique(),
            "mean_n": g.n_used.mean().round(0),
            "median_n": g.n_used.median(),
            "changed": _share(g, "changed"),
            "within": _share(g, "within \u03b4"),
            "inconcl": _share(g, "inconclusive"),
            "wrong_changed|null": _share(sub[sub.band == "<=1"].groupby(g.keys), "changed"),
            "wrong_within|>delta": _share(sub[sub.band != "<=1"].groupby(g.keys), "within \u03b4"),
            "coverage": g.covered.mean(),
        }
    )
    print(t.reindex(rows).dropna(how="all").round(3).to_string())
    print("--- by band: mean questions used / share 'changed' / share 'within delta'")
    g = sub.groupby(["design", "rule_cap", "band"], observed=True)
    t = pd.DataFrame(
        {
            "n": g.n_used.mean().round(0),
            "chg": _share(g, "changed").round(2),
            "win": _share(g, "within \u03b4").round(2),
        }
    ).unstack("band")
    t = t.reindex(rows).dropna(how="all")
    t.columns = [f"{b} {c}" for c, b in t.columns]
    cols = [f"{b} {c}" for b in STOP_BANDS for c in ("n", "chg", "win")]
    print(t[[c for c in cols if c in t.columns]].to_string())


# ---------------------------------------------------------------- power checks
# the pairs the detection checks pool: efficbench fine-tuned, our fine-tunes, test-bed stages
POWER_KINDS = {"extended": ["fine-tuned"], "ownruns": ["own fine-tune"], "testbed": STAGES}


def interval_rows(mode, methods):
    """`methods`' rows on the mode's POWER_KINDS pairs in its `_intervals/` predictions."""
    p = pd.read_csv(
        run_folder(mode, "_intervals") / "predictions.csv",
        usecols=["model_id", "kind", "true_score", "method", "k", "seed", "low_95", "high_95"],
    )
    return p[p.method.isin(methods) & p.kind.isin(POWER_KINDS[mode])]


def common_pairs(p, keys):
    """`p` with `common`: every method has an interval on all of the rows at `keys` (a pair at
    one k)."""
    ok = p.assign(ok=p.low_95.notna()).groupby([*keys, "method"]).ok.all()
    return p.join(ok.unstack("method", fill_value=False).all(axis=1).rename("common"), on=keys)


def strata_deff(d, p):
    """Flip strata (`flip_maps.strata` of propensity p) for one pair's per-question differences
    d: the design effect (stratified over uniform variance at the same k, no FPC), the
    never-flipped share, the share of d's flips outside it, and the oracle Neyman design effect."""
    never = p == 0
    s, W, a, _ = flip_maps.strata(p)
    Sh2 = np.array([d[s == h].var() for h in range(len(W))])
    S2, flips = d.var(), d != 0
    deff = np.sum(W**2 * Sh2 / a) / S2
    return deff, never.mean(), flips[~never].sum() / flips.sum(), np.sum(W * np.sqrt(Sh2)) ** 2 / S2
