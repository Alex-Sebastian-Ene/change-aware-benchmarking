"""Re-apply `run_pairs.conformal_intervals` to the saved Zhang-baseline predictions, with no
refit, and check that only the ridge's intervals move.

The ridge's conformal pool is one mean per model in `_zhang/` and every row's error in
`_zhang_v2/`. In `_zhang_v3/`, written here, each calibration model weighs 1 over its
non-missing errors (see the function's docstring).

Reads `results/irt/pairs/efficbench_mmlu_<mode>_zhang/` and `_zhang_v2/`, and the V-optimal rows
of `efficbench_mmlu_<mode>/`, `_intervals/` and `_intervals2/`. Writes
`efficbench_mmlu_<mode>_zhang_v3/` with run_liu_zhang.py's four files: `predictions.csv` with the
ridge's intervals recomputed, `summary.csv` from it (`run_pairs.summarise`), and `pairs.csv` and
`heldout_losses.csv` copied from `_zhang/`. Stops if that folder exists, and before writing if a
check fails. Prints:

- how many (k, model) groups of each method collapse to one score, and missing errors;
- V-optimal recomputed with the function against its saved intervals in the three folders
  (must be 0: its seeds repeat one draw, so its pool is one mean per model);
- every row of `_zhang/` other than the ridge's against the saved one (must be 0);
- the ridge's intervals against a separate floating-point version of the weighted rule, and
  against `_zhang_v2/` (the per-row pool);
- after writing, `_zhang_v3/predictions.csv` read back against `_zhang/`: which cells differ.

CSVs are read with `float_precision="round_trip"`, so every float reads back as the value
written and the checks can ask for a difference of exactly 0.

    uv run --group irt python scripts/irt/pairs/rebuild_zhang.py extended|ownruns|testbed
"""

import shutil
import sys

import locations  # first: puts scripts/irt on the path for run_pairs
import numpy as np
import pandas as pd
import run_pairs as rp

MODE = sys.argv[1]
RIDGE = "random + ridge (Zhang)"
ENDS = ["low_80", "high_80", "low_95", "high_95"]
KEYS = ["k", "split", "model_id"]
SOURCE = locations.run_folder(MODE, "_zhang")
PREVIOUS = locations.run_folder(MODE, "_zhang_v2")
TARGET = locations.run_folder(MODE, "_zhang_v3")


def read(path, **kwargs):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip", **kwargs)


def largest_gap(a, b):
    """Largest absolute difference between two numeric frames; inf if their NaNs differ."""
    a, b = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    both = ~np.isnan(a)
    return float(np.abs(a[both] - b[both]).max(initial=0.0))


def frames_gap(new, old):
    """Largest difference over numeric columns, and the other columns that differ anywhere."""
    numeric = [c for c in old.columns if pd.api.types.is_numeric_dtype(old[c])]
    text = [c for c in old.columns if c not in numeric]
    unequal = [
        c for c in text if not new[c].fillna("").astype(str).equals(old[c].fillna("").astype(str))
    ]
    return largest_gap(new[numeric], old[numeric]), unequal


def describe(rows):
    """Groups whose non-missing error is the same for every seed, groups, missing errors."""
    same = rows.groupby(KEYS).abs_error.nunique().eq(1)
    return int(same.sum()), len(same), int(rows.abs_error.isna().sum())


def check_voptimal():
    worst = 0.0
    for suffix in ("", "_intervals", "_intervals2"):
        path = locations.run_folder(MODE, suffix) / "predictions.csv"
        saved = read(path, usecols=["method", *KEYS, "seed", "pred_score", "abs_error", *ENDS])
        saved = saved[saved.method == rp.VOPTIMAL].reset_index(drop=True)
        new = rp.conformal_intervals(saved.drop(columns=ENDS).copy())
        gap = largest_gap(new[ENDS], saved[ENDS])
        n_same, n_groups, missing = describe(saved)
        print(
            f"  {path.parent.name + '/':42s} {len(saved):7d} rows, {n_same}/{n_groups} groups "
            f"collapsed, {missing} missing errors, largest difference {gap:.1e}",
            flush=True,
        )
        worst = max(worst, gap)
    return worst


def float_reference(rows):
    """The weighted rule computed separately in floating point: per (k, test fold), each other-fold
    model weighs 1 over its non-missing errors (one score if they are all equal)."""
    out = pd.DataFrame(index=rows.index, columns=ENDS, dtype=float)
    for (k, split), test in rows.groupby(["k", "split"]):
        other = rows[(rows.k == k) & (rows.split != split)].dropna(subset=["abs_error"])
        scores, weights = [], []
        for _, g in other.groupby("model_id"):
            e = g.abs_error.to_numpy()
            if (e == e[0]).all():
                scores.append([e.mean()])
                weights.append([1.0])
            else:
                scores.append(e)
                weights.append(np.full(len(e), 1 / len(e)))
        s, w = np.concatenate(scores), np.concatenate(weights)
        order = np.argsort(s, kind="stable")
        cumulative = np.cumsum(w[order])
        for level in (80, 95):
            hit = np.flatnonzero(cumulative >= level / 100 * (len(scores) + 1) - 1e-9)
            half = s[order][hit[0]] if len(hit) else np.inf
            out.loc[test.index, f"low_{level}"] = test.pred_score - half
            out.loc[test.index, f"high_{level}"] = test.pred_score + half
    return out


def main():
    if TARGET.exists():
        raise SystemExit(f"{TARGET} exists; this script does not overwrite it.")
    print(f"##### {MODE}: re-applying run_pairs.conformal_intervals (model-weighted pool)")
    print("--- V-optimal + IRT score gap, recomputed with the function vs saved", flush=True)
    vopt_gap = check_voptimal()

    saved = read(SOURCE / "predictions.csv")
    records = rp.conformal_intervals(saved.copy(), method=RIDGE)
    is_ridge = records.method == RIDGE
    n_same, n_groups, missing = describe(saved[is_ridge])
    print(f"--- {RIDGE}: {n_same}/{n_groups} groups collapsed; {missing} missing errors")
    other_gap, other_text = frames_gap(records[~is_ridge], saved[~is_ridge])
    print(
        f"--- rows other than the ridge's ({int((~is_ridge).sum())}): largest difference "
        f"{other_gap:.1e}; other columns that differ: {other_text or 'none'}"
    )
    ridge_cols = [c for c in saved.columns if c not in ENDS]
    ridge_gap, ridge_text = frames_gap(
        records.loc[is_ridge, ridge_cols], saved.loc[is_ridge, ridge_cols]
    )
    print(
        f"--- ridge rows, columns other than the interval ends: largest difference "
        f"{ridge_gap:.1e}; other columns that differ: {ridge_text or 'none'}"
    )
    ridge = records[is_ridge]
    reference_gap = largest_gap(ridge[ENDS], float_reference(ridge))
    print(
        f"--- ridge interval ends against the floating-point rule: largest difference "
        f"{reference_gap:.1e}"
    )
    previous = read(PREVIOUS / "predictions.csv", usecols=["method", *ENDS])
    previous = previous[previous.method == RIDGE]
    for level in (80, 95):
        new_half = (ridge[f"high_{level}"] - ridge[f"low_{level}"]).to_numpy() / 2
        old_half = (previous[f"high_{level}"] - previous[f"low_{level}"]).to_numpy() / 2
        change = (new_half - old_half) * 100
        print(
            f"--- {level}% half-width against _zhang_v2/ (per-row pool): wider in "
            f"{np.mean(change > 1e-12):.3f} of rows, narrower in {np.mean(change < -1e-12):.3f}; "
            f"median change {np.median(change):+.3f} points, largest {change.max():+.3f}"
        )
    if max(vopt_gap, other_gap, ridge_gap) > 0 or other_text or ridge_text or reference_gap > 1e-12:
        raise SystemExit("A check failed; nothing written.")

    TARGET.mkdir(parents=True)
    for name in ("pairs.csv", "heldout_losses.csv"):
        shutil.copy2(SOURCE / name, TARGET / name)
    records.to_csv(TARGET / "predictions.csv", index=False)
    summary = rp.summarise(records)
    summary.to_csv(TARGET / "summary.csv", index=False)

    back = read(TARGET / "predictions.csv")
    differs = []
    for column in saved.columns:
        a, b = back[column], saved[column]
        same = (a == b) | (a.isna() & b.isna())
        if not same.all():
            differs += [(m, column, int(n)) for m, n in back[~same].method.value_counts().items()]
    print(f"--- {TARGET.name}/predictions.csv read back against _zhang/: cells that differ")
    for method, column, n in differs:
        print(f"  {method:30s} {column:8s} {n:7d} rows")
    if {m for m, _, _ in differs} - {RIDGE} or {c for _, c, _ in differs} - set(ENDS):
        raise SystemExit("Something other than the ridge's interval ends differs.")

    print(f"--- {RIDGE}, all pairs: _zhang, _zhang_v2, _zhang_v3 (mean widths in points)")
    frames = {
        "_zhang": rp.summarise(saved),
        "_zhang_v2": pd.read_csv(PREVIOUS / "summary.csv"),
        "_zhang_v3": summary,
    }
    for k in (100, 500):
        for name, frame in frames.items():
            row = frame[(frame.method == RIDGE) & (frame.kind == "all") & (frame.k == k)].iloc[0]
            print(
                f"  k={k:3d} {name:10s} cov80 {row.coverage_80:.3f}  "
                f"cov95 {row.coverage_95:.3f}  width95 {row.width_95 * 100:.2f}"
            )
    print(f"Saved to {TARGET}")


if __name__ == "__main__":
    main()
