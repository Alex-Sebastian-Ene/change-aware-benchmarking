"""What every part of the system adds on MMLU-Pro, with the same 200 questions throughout.

Each step keeps the ones before it:
1. `V-optimal MIRT`: adaptive questions, started from the average model (original.py's rows),
2. `start from the base`: the IRT model keeps the base's answers, half of the questions are random,
3. `learned correction`: a forest has learned from past fine-tunes how that estimate is wrong,
4. `kernel regression`: the forest also sees a second, different estimate (cabench.regression),
5. `random answers check it`: weighed against the unbiased estimate from the random half,
6. `look back`: earlier checkpoints' misses and the trend (runs only),
7. `subjects together`: cabench.areas.

Writes results/irt/pro/steps.parquet, a row per step, checkpoint and area, in points.

Run: uv run --group irt --group matrix python scripts/irt/pro_steps.py [source ...]
"""

import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd
from pro_data import PRO_SUBJECTS
from pro_report import OUT, SOURCES, TRACKER
from tracker import RUN, as_live

from cabench.areas import area_report, learn_areas
from cabench.regression import COLUMNS
from cabench.track import correct_rows, learn_corrections

K = 200
KEY = ["run", "base", "seed", "step"]


def without_regression(rows, past):
    """The learned estimate of a correction that has not seen the kernel regression."""
    rows, past = (d.drop(columns=list(COLUMNS)) for d in (rows, past))
    return correct_rows(rows, learn_corrections(past)).learned


def reported(rows, learned):
    """area_report's changes of every run, next to the rows."""
    parts = []
    for case, g in rows.groupby(KEY[:-1]):
        a = area_report(g, learned)[0][["checkpoint", "area", "change"]]
        a = a.rename(columns={"checkpoint": "step", "area": "target"})
        parts.append(a.assign(**dict(zip(KEY, case, strict=False))))
    out = pd.concat(parts)
    return rows[[*KEY, "target"]].merge(out, "left", [*KEY, "target"]).change.to_numpy() / 100


def steps(source):
    rows, past = (pd.read_parquet(TRACKER / f"{source}{part}.parquet") for part in ("", "_past"))
    rows = rows[rows.k == K]
    past, parts = past[past.k == K], []

    def one(fold):
        # as_live sorts runs like this, so the rows stay next to each other
        mine = rows[rows.fold == fold].sort_values([*RUN, "target", "step"], ignore_index=True)
        history = past[past.fold == fold]
        live = as_live(mine).sort_index()
        learned = learn_areas(history, PRO_SUBJECTS)
        return mine[["fold", *KEY, "target", "true_change"]].assign(**{
            "start from the base": mine.estimate,
            "learned correction": without_regression(mine, history),
            "kernel regression": mine.learned,
            "random answers check it": mine.change,
            "look back": live.change,
            "subjects together": reported(live, learned),
        })  # fmt: skip

    with ThreadPoolExecutor(5) as threads:
        parts = list(threads.map(one, sorted(rows.fold.unique())))
    out = pd.concat(parts, ignore_index=True)
    first = pd.read_parquet(TRACKER / f"{source}_original.parquet")
    first = first[(first.system == "original") & (first.k == K)]
    keys = ["fold", "run", "base", "step", "target"]
    first = first[[*keys, "change"]].rename(columns={"change": "V-optimal MIRT"})
    out = out.merge(first, "left", keys)
    out = out.melt(["fold", *KEY, "target", "true_change"], var_name="name", value_name="change")
    out = out[out.target.isin([*PRO_SUBJECTS, "overall"])].dropna(subset="change")
    return out.assign(source=source, change=100 * out.change, true_change=100 * out.true_change)


def main():
    with ProcessPoolExecutor(3) as workers:
        out = pd.concat(workers.map(steps, sys.argv[1:] or SOURCES), ignore_index=True)
    out.to_parquet(OUT / "steps.parquet", index=False)
    out["part"] = out.target.eq("overall").map({True: "whole", False: "subject"})
    out["error"] = out.change - out.true_change
    g = out.groupby(["part", "source", "name"]).error
    table = pd.DataFrame({"error": g.apply(lambda e: e.abs().mean()), "spread": g.std()})
    print(table.unstack(1).round(2).to_string())


if __name__ == "__main__":
    main()
