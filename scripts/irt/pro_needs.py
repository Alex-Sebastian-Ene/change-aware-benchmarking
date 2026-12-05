"""What the system needs on MMLU-Pro: a full run of the base, a run of checkpoints, and IRT.

Compares, on the same fine-tunes:
- `ours` with a base that has answered everything, from 50 to 500 questions per checkpoint,
- `base 100`, `base 500`, `base 2000`: the base only answered so many random questions and a panel,
- `public base`: the base was not asked, the leaderboard's published answers are used,
- `no IRT`: random questions, the kernel regression and all that past fine-tunes teach,
- `same random questions`: the difference on k random questions that both models answered,
- `checkpoint only`: the checkpoint's score on k random questions minus the base's known score.

Each is read as a run and as a `pair`: the base and one checkpoint, as if there were no others.

Needs tracker.py's rows with the names <source>_small (ks=50,100), <source>_base100 (and so on),
<source>_public and <source>_noirt. Writes results/irt/pro/needs.parquet, in points.

Run: uv run --group irt --group matrix python scripts/irt/pro_needs.py
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from pro_data import PRO_SUBJECTS
from pro_report import OUT, TRACKER, calls, part_of
from tracker import as_live

from cabench.areas import area_report, learn_areas, table

SOURCES = {"pro": range(5), "team_pro": range(1)}
FILES = {"": "ours", "_small": "ours", "_base100": "base 100", "_base500": "base 500",
         "_base2000": "base 2000", "_public": "public base", "_noirt": "no IRT"}  # fmt: skip
CASE = ["run", "base", "seed"]


def as_pairs(rows):
    """Every checkpoint as a run of its own."""
    runs = rows.run + " | " + rows.step.astype(str)
    return rows.assign(run=runs, step=0)


def reported(rows, learned):
    """One row per checkpoint and area with the system's change and call, and the true change."""
    parts, names = [], learned["names"]
    for case, g in as_live(rows).groupby(CASE):
        a = area_report(g, learned)[0]
        for column in ("true_change", "unbiased", "score_only"):
            if column in g:
                a[column] = 100 * table(g, "step", names, column).stack().to_numpy()
        a["base_score"] = 100 * table(g, "step", names, "parent_score").stack().to_numpy()
        parts.append(a.assign(**dict(zip(CASE, case, strict=True))))
    return pd.concat(parts)


def one(job):
    (source, fold), (end, name) = job
    path = TRACKER / f"{source}{end}.parquet"
    if not path.exists():
        return []
    rows, past = pd.read_parquet(path), pd.read_parquet(TRACKER / f"{source}{end}_past.parquet")
    rows, past = rows[rows.fold == fold], past[past.fold == fold]
    parts = []
    for k, g in rows.groupby("k"):
        learned = learn_areas(past[past.k == k], PRO_SUBJECTS)
        ways = {"run": g} if source == "pro" else {"run": g, "pair": as_pairs(g)}
        for way, of_way in ways.items():
            case = {"source": source, "fold": fold, "k": k, "way": way}
            a = reported(of_way, learned).assign(**case)
            parts.append(a.assign(system=name))
            if name == "no IRT" and way == "run":
                for column, plain in (("unbiased", "same random questions"),
                                      ("score_only", "checkpoint only")):  # fmt: skip
                    parts.append(a.assign(change=a[column], call="", system=plain))
    return parts


def main():
    jobs = product([(s, f) for s, folds in SOURCES.items() for f in folds], FILES.items())
    with ProcessPoolExecutor(5) as workers:
        out = pd.concat([p for parts in workers.map(one, jobs) for p in parts], ignore_index=True)
    out = out.drop(columns=["unbiased", "score_only"], errors="ignore")
    out = out.assign(part=part_of(out), error=(out.change - out.true_change).abs())
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "needs.parquet", index=False)
    out = out[~out.run.str.contains("twin")]
    table = out.groupby(["source", "way", "part", "system", "k"]).error.mean().unstack()
    print("error in points by questions per checkpoint\n", table.round(2).to_string())
    for way, g in out[out.call != ""].groupby("way"):
        print(f"\ncalls, {way}\n", calls(g.assign(source=g.source + " " + g.system)).round(1))


if __name__ == "__main__":
    np.seterr(all="ignore")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    main()
