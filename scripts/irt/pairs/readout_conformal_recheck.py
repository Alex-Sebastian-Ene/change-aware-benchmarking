"""Every conformal interval in the pair runs, recomputed with per-row calibration.

The conformal steps of the pair runs calibrate a fold on one score per pair from the other folds
(for the ridge, the mean over the 20 seeds). This read-out recomputes each interval from the saved
predictions with the same folds, ks, levels, scores and quantile rule
(`cabench.intervals.conformal_quantile`), once with that pool ("protocol", which must reproduce
the saved intervals) and once with every other-fold row's score in the pool ("per row"). No IRT
fit is rerun and nothing is written; the point estimates are the saved ones.

Methods, and the step each interval comes from:
- `V-optimal + IRT score gap`: `run_pairs.conformal_intervals`, |error|.
- `V-optimal + scaled conformal`, `MBAT, no regression`: `run_intervals.scaled_conformal`,
  |error| / scale.
- `MBAT`: `run_intervals.mbat_regression`, cross-fitted |residual| / scale.
- `MBAT, within-kind regression`: `run_intervals_round2.mbat_grouped`, cross-fitted
  |residual| / scale.
- `random + ridge (Zhang)`: `run_pairs.conformal_intervals(method=RIDGE)` in run_liu_zhang.py.

Inputs: `results/irt/pairs/efficbench_mmlu_<mode>_intervals2/predictions.csv` (the five IRT
methods; the first four have the same rows in `efficbench_mmlu_<mode>` and `_intervals`) and
`results/irt/pairs/efficbench_mmlu_<mode>_zhang/predictions.csv` (the ridge). Prints to stdout.
The ridge's intervals checked here are those in `_zhang/`. `run_pairs.conformal_intervals`
itself uses a model-weighted pool (`_zhang_v3/`), which gives every seed-constant method the
same intervals.

    uv run --group irt python scripts/irt/pairs/readout_conformal_recheck.py <mode> [population]

with <mode> one of extended, ownruns, testbed. `population` (ownruns and testbed) adds a
supplement that calibrates the Qwen subsets within their own population: own fine-tunes and
twins on our pairs from the other fine-tuning runs (leave one run out), a test-bed stage on the
other base's pairs of that stage, and on the same base's other chains of that stage. It uses one
score per pair for a method whose estimate is the same for every seed, one per row otherwise.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import run_folder  # noqa: E402

from cabench.intervals import conformal_quantile  # noqa: E402

MODE = sys.argv[1]
POPULATION = "population" in sys.argv[2:]
DELTA = 0.01
LEVELS = (80, 95)
SHOWN = (100, 500)
RIDGE_LAMBDA = 1e-3  # run_intervals.RIDGE
VOPT, SCALED = "V-optimal + IRT score gap", "V-optimal + scaled conformal"
MBAT, MBAT_RAW = "MBAT", "MBAT, no regression"
MBAT_KIND = "MBAT, within-kind regression"
RIDGE = "random + ridge (Zhang)"
IRT_METHODS = [VOPT, SCALED, MBAT_RAW, MBAT, MBAT_KIND]
METHODS = [*IRT_METHODS, RIDGE]
REGRESSION = {MBAT: None, MBAT_KIND: "kind"}  # grouping of the MBAT ridge
SCALED_SCORE = {SCALED, MBAT_RAW, *REGRESSION}
PAIR = ["model_id", "parent"]
SAVED = ["low_80", "high_80", "low_95", "high_95"]
COLUMNS = ["method", "k", "seed", "split", "model_id", "parent", "root", "kind", "pred_score"]
COLUMNS += ["true_score", "scale", "parent_score", "flip_obs", *SAVED]


def load():
    irt = pd.read_csv(
        run_folder(MODE, "_intervals2") / "predictions.csv", usecols=COLUMNS, low_memory=False
    )
    irt = irt[irt.method.isin(IRT_METHODS)]
    ridge = pd.read_csv(
        run_folder(MODE, "_zhang") / "predictions.csv",
        usecols=[c for c in COLUMNS if c not in ("scale", "parent_score", "flip_obs")],
        low_memory=False,
    )
    records = pd.concat([irt, ridge[ridge.method == RIDGE]], ignore_index=True)
    # the MBAT regressions start from the raw MBAT estimate, which is the no-regression row's
    raw = records[records.method == MBAT_RAW].set_index(["k", "seed", *PAIR]).pred_score
    keys = pd.MultiIndex.from_frame(records[["k", "seed", *PAIR]])
    records["raw"] = np.where(records.method.isin(list(REGRESSION)), raw.reindex(keys), np.nan)
    return records


# ---------------------------------------------------------------- MBAT's ridge correction
def design(df, kinds):
    dummies = [(df.kind == kind).to_numpy(float) for kind in kinds[1:]]
    return np.column_stack([np.ones(len(df)), df.parent_score, df.flip_obs, *dummies])


def ridge_fit(train, kinds):
    X, y = design(train, kinds), (train.raw - train.true_score).to_numpy()
    return np.linalg.solve(X.T @ X + RIDGE_LAMBDA * np.eye(X.shape[1]), X.T @ y)


class Correction:
    """The ridge correction of MBAT's raw estimate at one k, fitted on one row per pair.

    by=None is `run_intervals.mbat_regression` (one fit on the kinds of the whole run); by="root"
    or "kind" is `run_intervals_round2.mbat_grouped` (a fit per group, no correction for a group
    without training pairs).
    """

    def __init__(self, unique, kinds, by):
        self.unique, self.kinds, self.by, self.cache = unique, kinds, by, {}

    def shift(self, df, leave_out):
        leave_out = frozenset(leave_out)
        train = self.unique[~self.unique.split.isin(leave_out)]
        if self.by is None:
            if leave_out not in self.cache:
                self.cache[leave_out] = ridge_fit(train, self.kinds)
            return design(df, self.kinds) @ self.cache[leave_out]
        shift = np.zeros(len(df))
        for value, position in df.groupby(self.by).indices.items():
            if (leave_out, value) not in self.cache:
                group = train[train[self.by] == value]
                kinds = sorted(group.kind.unique())
                b = None if group.empty else ridge_fit(group, kinds)
                self.cache[leave_out, value] = kinds, b
            kinds, b = self.cache[leave_out, value]
            if b is not None:
                shift[position] = design(df.iloc[position], kinds) @ b
        return shift


def corrections(records):
    """{(method, k): Correction} for the three MBAT regressions."""
    kinds = sorted(records.kind.unique())
    out = {}
    for method, by in REGRESSION.items():
        rows = records[records.method == method]
        for k, at_k in rows.groupby("k"):
            out[method, k] = Correction(at_k.drop_duplicates(PAIR), kinds, by)
    return out


# ---------------------------------------------------------------- scores and intervals
def scores(rows, method, k, test_fold, fits):
    """Each row's conformity score when the test fold is `test_fold`.

    For the MBAT regressions a row of fold g gets the residual of a correction fitted without the
    test fold and g, as in the protocol's cross-fit (without the test fold alone when g is it).
    """
    if method not in REGRESSION:
        error = (rows.pred_score - rows.true_score).abs()
        return error / rows.scale if method in SCALED_SCORE else error
    out = pd.Series(np.nan, index=rows.index)
    for g, part in rows.groupby("split"):
        shift = fits[method, k].shift(part, {test_fold, g})
        out.loc[part.index] = (part.raw - shift - part.true_score).abs() / part.scale
    return out


def estimate(rows, method, k, fold, fits):
    """The point estimate: saved, and for the MBAT regressions recomputed (checked against it)."""
    if method not in REGRESSION:
        return rows.pred_score
    return rows.raw - fits[method, k].shift(rows, {fold})


def add_interval(test, centre, pool, method, name):
    """Add `low_<level>_<name>` and `high_<level>_<name>`: centre +/- the pool's conformal
    quantile, times the row's scale for the scaled scores."""
    scale = test.scale if method in SCALED_SCORE else 1.0
    for level in LEVELS:
        half = conformal_quantile(pool.to_numpy(), level) * scale
        test[f"low_{level}_{name}"] = centre - half
        test[f"high_{level}_{name}"] = centre + half


def recompute(records, fits):
    """Rows with protocol (`*_protocol`) and per-row (`*_row`) intervals, and the largest gaps
    between the recomputed protocol estimate and intervals and the saved ones."""
    parts, gaps = [], {}
    for (method, k, fold), test in records.groupby(["method", "k", "split"]):
        rows = records[(records.method == method) & (records.k == k)]
        cal = rows[rows.split != fold]
        s = scores(cal, method, k, fold, fits)
        pools = {"protocol": s.groupby([cal.split, *[cal[c] for c in PAIR]]).mean(), "row": s}
        centre = estimate(test, method, k, fold, fits)
        test = test.copy()
        for name, pool in pools.items():
            add_interval(test, centre, pool, method, name)
        gap = [float((centre - test.pred_score).abs().max())]
        for end in (f"{side}_{level}" for level in LEVELS for side in ("low", "high")):
            gap.append(float((test[f"{end}_protocol"] - test[end]).abs().max()))
        gaps[method] = max(gaps.get(method, 0.0), *gap)
        parts.append(test)
    return pd.concat(parts), gaps


# ---------------------------------------------------------------- subsets and metrics
def subsets(r):
    return judging.subsets(
        MODE,
        r.kind,
        ownruns={
            "own fine-tunes": "own fine-tune",
            "twins": "twin",
            "efficbench fine-tuned": "fine-tuned",
        },
        extended={"efficbench fine-tuned": "fine-tuned", "all 97": r.kind.notna()},
    )


def metrics(df, name):
    """Coverage, median 95% width (points), false alarms and detection for one calibration."""
    covered = {
        level: df.true_score.between(df[f"low_{level}_{name}"], df[f"high_{level}_{name}"])
        for level in LEVELS
    }
    low, high, true = df[f"low_95_{name}"], df[f"high_95_{name}"], df.true_score
    null = true.abs() <= DELTA
    alarm = null & ((low > DELTA) | (high < -DELTA))
    detected = judging.detected(true, low, high, DELTA)
    cov80, cov95 = covered[80].mean(), covered[95].mean()
    return {
        "cov80": cov80,
        "cov95": cov95,
        "width95": 100 * (high - low).median(),
        "alarms": int(alarm.sum()),
        "null rows": int(null.sum()),
        "detect": detected[~null].mean(),
        "verdict": "FAIL" if cov95 < 0.93 or cov80 < 0.77 else "ok",
    }


def table(r, names):
    """One line per method, subset and shown k; a column pair per calibration in `names`."""
    rows = []
    for subset, mask in subsets(r).items():
        for method in METHODS:
            for k in SHOWN:
                df = r[mask & (r.method == method) & (r.k == k)]
                if df.empty:
                    continue
                line = {"subset": subset, "method": method, "k": k, "pairs": df.model_id.nunique()}
                for name in names:
                    for key, value in metrics(df, name).items():
                        line[f"{key} {name}"] = value
                rows.append(line)
    return pd.DataFrame(rows)


def show(t, names):
    keys = ["cov80", "cov95", "width95", "alarms", "detect", "verdict"]
    columns = ["subset", "method", "k", "pairs", f"null rows {names[0]}"]
    columns += [f"{key} {n}" for key in keys for n in names]
    print(t[columns].round(3).to_string(index=False))


# ---------------------------------------------------------------- population supplement
def run_of(child):
    """Our fine-tuning run: the child's name without its step (and twin) suffix."""
    return re.sub(r"-step\d+(-twin)?$", "", child)


def population_pools(r):
    """Add each pair's calibration unit to `r` (our run, or the test-bed chain); return
    {label: (tested kind, pool)}, where pool(rows, test) masks the calibration rows among one
    method's rows at one k for the test rows of one unit."""
    if MODE == "ownruns":
        r["unit"] = r.model_id.map(run_of)
        ours = ["own fine-tune", "twin"]

        def other_runs(rows, test):
            return rows.kind.isin(ours) & (rows.unit != test.unit.iloc[0])

        return {
            "own fine-tunes, other runs": ("own fine-tune", other_runs),
            "twins, other runs": ("twin", other_runs),
        }
    r["unit"] = r.model_id.str.rsplit("-", n=1).str[0]
    out = {}
    for s in range(1, 5):
        kind = f"stage {s}"

        def other_base(rows, test, kind=kind):
            return (rows.kind == kind) & (rows.parent != test.parent.iloc[0])

        def same_base(rows, test, kind=kind):
            first = test.iloc[0]
            return (rows.kind == kind) & (rows.parent == first.parent) & (rows.unit != first.unit)

        out[f"{kind}, other base"] = (kind, other_base)
        out[f"{kind}, same base, other chains"] = (kind, same_base)
    return out


def population(r, fits, seed_constant):
    """Intervals for the Qwen subsets calibrated within their own population (supplement)."""
    pools = population_pools(r)
    by_method = dict(tuple(r.groupby(["method", "k"])))
    lines = []
    for label, (kind, pool_of) in pools.items():
        for method in METHODS:
            for k in SHOWN:
                rows = by_method[method, k]
                tests = rows[rows.kind == kind]
                if tests.empty:
                    continue
                parts = []
                for (fold, _), test in tests.groupby(["split", "unit"]):
                    cal = rows[pool_of(rows, test)]
                    s = scores(cal, method, k, fold, fits)
                    if seed_constant[method]:
                        s = s.groupby([cal[c] for c in PAIR]).first()
                    centre = estimate(test, method, k, fold, fits)
                    test = test.copy()
                    add_interval(test, centre, s, method, "pop")
                    test["pool"] = len(s)
                    parts.append(test)
                df = pd.concat(parts)
                line = {"pool": label, "method": method, "k": k, "pairs": df.model_id.nunique()}
                line["pool size"] = int(df.pool.median())
                line.update(metrics(df, "pop"))
                lines.append(line)
    return pd.DataFrame(lines)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    records = load()
    fits = corrections(records)
    spread = records.groupby(["method", "k", *PAIR]).pred_score.agg(lambda s: s.max() - s.min())
    seed_constant = (spread.groupby("method").max() == 0).to_dict()
    r, gaps = recompute(records, fits)
    print(f"##### {MODE}: conformal intervals, protocol pool (one mean per pair) against per row")
    print(
        f"delta = {DELTA * 100:g} point; coverage and detection are shares of rows, widths in "
        "points"
    )
    print("--- recomputed protocol vs saved: largest gap in estimate or interval end; seeds")
    for method in METHODS:
        same = "same estimate for every seed" if seed_constant[method] else "estimate varies"
        print(f"  {method:32s} {gaps[method]:.1e}  {same}")
    show(table(r, ["protocol", "row"]), ["protocol", "row"])
    if POPULATION and MODE != "extended":
        print("\n--- supplement: calibration within the population (one score per pair for")
        print("    methods whose estimate is the same for every seed, one per row otherwise)")
        print(population(r, fits, seed_constant).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
