"""Two interval methods on top of run_intervals.py: drift 25 by kind, and MBAT with a
within-kind regression.

Runs run_intervals.py (all twelve methods, unchanged) and adds two methods in the step that
needs other folds. A per-root regression is not run: folds hold out whole lineage roots, so it
never has training pairs and always equals `MBAT, no regression`.

Inputs: as run_intervals.py; `--saved` reads `efficbench_mmlu_<mode>_intervals/predictions.csv`.
Writes: `results/irt/pairs/efficbench_mmlu_<mode>_intervals2/` (`run_pairs.run`'s files);
`--smoke` writes `..._intervals2_smoke/`; `--saved` writes only the two new methods' rows to
`results/irt/pairs/efficbench_mmlu_<mode>_intervals2_saved/new_methods.csv`.
Overrides: run_intervals.py's overrides of run_pairs, and `run_pairs.conformal_intervals` again
(this module's version runs run_intervals' steps, then the two new ones).

    uv run --group irt python scripts/irt/pairs/run_intervals_round2.py <mode> [--smoke|--saved]

with <mode> one of extended, ownruns, testbed.

--saved post-processes run_intervals.py's predictions.csv instead (no IRT fit): the new methods
only use columns that run stores, so this checks the code and should match the full run exactly.
"""

import sys

import numpy as np
import pandas as pd
import run_intervals as ip  # parses argv, patches run_pairs

rp, op = ip.rp, ip.op
SAVED = "--saved" in sys.argv
DRIFT_KIND = "V-optimal + drift 25 by kind"
MBAT_KIND = "MBAT, within-kind regression"


def add_copies(records):
    """New method rows: drift inputs and MBAT's raw estimate, with no estimate or interval yet."""
    blank = ["low_80", "high_80", "low_95", "high_95"]
    drift = records[records.method == ip.DRIFT].assign(method=DRIFT_KIND, pred_score=np.nan)
    raw = records[records.method == ip.MBAT_RAW]
    copies = [drift, raw.assign(method=MBAT_KIND)]
    copies = [c.assign(**{b: np.nan for b in blank}) for c in copies]
    return pd.concat([records, *copies], ignore_index=True)


def mbat_grouped(records, method, by):
    """MBAT's ridge correction fitted only on other-fold training pairs with the same `by` value.

    Calibration residuals are cross-fitted as in ip.mbat_regression (ip.mbat_conformal), and a
    pair whose group has no such training pairs keeps the raw MBAT estimate (fallback = True). The
    conformal pool is every other-fold pair, as for MBAT.
    """
    records["fallback"] = pd.Series(pd.NA, index=records.index, dtype="boolean")

    def correction(df, pool, leave_out):
        shift, fell = np.zeros(len(df)), np.ones(len(df), dtype=bool)
        for value, position in df.groupby(by).indices.items():
            train = pool[~pool.split.isin(leave_out) & (pool[by] == value)]
            if train.empty:
                continue
            kinds = sorted(train.kind.unique())
            shift[position] = ip.mbat_features(df.iloc[position], kinds) @ ip.mbat_fit(train, kinds)
            fell[position] = False
        return shift, fell

    records = ip.mbat_conformal(records, method, correction)
    at = records[(records.method == method) & (records.k == rp.CHECK_K)]
    per_pair = at.groupby(["model_id", "parent"]).fallback.first()
    print(
        f"{method}: fallback to no regression for {int(per_pair.sum())} of {len(per_pair)} pairs "
        f"at k={rp.CHECK_K}",
        flush=True,
    )
    return records


def new_steps(records):
    records = mbat_grouped(records, MBAT_KIND, "kind")
    keys = ["split", "root", "kind"]
    records = ip.drift(records, DRIFT_KIND, keys, DRIFT_KIND, f"groups {keys}")
    records["signed_error"] = records.pred_score - records.true_score
    records["abs_error"] = records.signed_error.abs()
    return records


_conformal_intervals = rp.conformal_intervals  # ip.conformal_intervals: the twelve methods


def conformal_intervals(records):
    return new_steps(_conformal_intervals(add_copies(records)))


rp.conformal_intervals = conformal_intervals


def main():
    if not SAVED:
        ip.main("_intervals2")
        return
    source = op.run_folder(op.MODE, "_intervals") / "predictions.csv"
    records = new_steps(add_copies(pd.read_csv(source, low_memory=False)))
    target = op.run_folder(op.MODE, "_intervals2_saved") / "new_methods.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    records[records.method.isin([DRIFT_KIND, MBAT_KIND])].to_csv(target, index=False)
    print(f"Saved to {target}")


if __name__ == "__main__":
    main()
