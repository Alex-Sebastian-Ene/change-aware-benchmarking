"""What changed on MMLU-Pro, by subject, against the parent and the checkpoint before.

Compares the updated system with the V-optimal MIRT that it grew out of and with the same random
questions for both models, checks the calls, and writes the report of every one of our own runs.

Needs the rows of tracker.py, original.py and pro_methods.py for the sources, and the
banks `pro` and `pro_own` of index_bank.py. Writes to results/irt/pro/:
- rows.parquet: a row per checkpoint and area (the subjects, `overall`), in points,
- runs.parquet: a row per checkpoint with the average score, the index and the dimensions,
- team/<run>.csv: our runs as a user of the system sees them (500 questions, one seed).

Run: uv run --group irt --group matrix python scripts/irt/pro_report.py [source ...]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from efficbench import ROOT
from index_bank import load_bank
from pro_data import OUT as TRACKER
from pro_data import PRO_SUBJECTS
from tracker import as_live

from cabench.areas import NOISE, WHOLE_NOISE, area_report, learn_areas, table
from cabench.index import capability
from cabench.track import OVERALL

OUT = ROOT / "results/irt/pro"
SOURCES = {
    "pro": "409 fine-tunes",
    "built_pro_dev": "built runs (development)",
    "built_pro_fresh": "built runs (final test)",
    "ladders_pro": "damaged models (development)",
    "ladders_pro_final": "damaged models (final test)",
    "team_pro": "fine-tunes of Qwen2.5 and SmolLM2 (final test)",
}
DEVELOPMENT = ["pro", "built_pro_dev", "ladders_pro"]
CASE = ["source", "k", "fold", "run", "base", "seed"]
SIZES = [0, 1, 2, 4, 8, 100]


def index_of(scores, bank):
    """The capability index of rows x subjects, 100 for the bank's average model."""
    return capability(np.clip(scores, 0, 1), bank).mean(0)


def reports(source):
    """(rows per area, rows per checkpoint) of every run of a source, with the true values."""
    rows = pd.read_parquet(TRACKER / f"{source}.parquet")
    past = pd.read_parquet(TRACKER / f"{source}_past.parquet")
    areas, runs = [], []
    for (k, fold), of_fold in rows.groupby(["k", "fold"]):
        learned = learn_areas(past[(past.k == k) & (past.fold == fold)], PRO_SUBJECTS)
        bank, subjects = load_bank(source, fold)
        for (run, base, seed), g in as_live(of_fold).groupby(["run", "base", "seed"]):
            case = dict(zip(CASE, (source, k, fold, run, base, seed), strict=True))
            a, dimensions = area_report(g, learned)
            for column in ("true_change", "random"):
                wide = 100 * table(g, "step", learned["names"], column)
                a[column] = wide.stack().to_numpy()
            before = a.groupby("area").true_change.shift(1, fill_value=0)
            a["true_step"] = a.true_change - before
            areas.append(a.assign(**case))
            start, values = table(g, "step", subjects, "parent_score").to_numpy(float), {}
            for name, column in (("", "change"), ("true_", "true_change")):
                change = a.pivot(index="checkpoint", columns="area", values=column)[subjects]
                change = change.to_numpy() / 100
                index, index_base = (index_of(s, bank) for s in (start + change, start))
                values |= {f"{name}index": index, f"{name}index_change": index - index_base,
                           f"{name}average_change": 100 * change.mean(1)}  # fmt: skip
            d = pd.DataFrame(values).assign(**case, checkpoint=dimensions.index)
            names = dict(zip(dimensions, [f"d{i + 1}" for i in range(3)], strict=True))
            d = d.join(dimensions.rename(columns=names).reset_index(drop=True))
            d["model"] = g.drop_duplicates("step").sort_values("step").checkpoint.to_numpy()
            runs.append(d.assign(**{f"{v} is": n for n, v in names.items()}))
    return pd.concat(areas, ignore_index=True), pd.concat(runs, ignore_index=True)


def other_methods(sources):
    """The rows of pro_methods.py. Each method gets the way of taking the change that has the lower
    error on the development data, separately for subjects and the whole."""
    read = {s: pd.read_parquet(TRACKER / f"{s}_methods.parquet").assign(source=s)
            for s in {*sources, *DEVELOPMENT}}  # fmt: skip
    d = pd.concat(read.values(), ignore_index=True).drop(columns="checkpoint")
    d = d.rename(columns={"step": "checkpoint", "target": "area"})
    d["part"], d["error"] = part_of(d), (d.change - d.true_change).abs()
    known = d[d.source.isin(DEVELOPMENT)].groupby(["system", "part", "way", "source"]).error.mean()
    best = known.groupby(["system", "part", "way"]).mean().unstack().idxmin(axis=1)
    ways = pd.MultiIndex.from_frame(d[["system", "part"]])
    d = d[(d.way.to_numpy() == best.loc[ways].to_numpy()) & d.source.isin(sources)]
    return d.assign(change=100 * d.change, true_change=100 * d.true_change)


def compared(d):
    """Estimates of every system, one row per system, checkpoint and area. 200 questions."""
    key = ["source", "fold", "run", "base", "checkpoint", "area"]
    d = d[d.k == 200]
    parts = [d.assign(system="updated"), d.assign(system="random", change=d.random)]
    for source in d.source.unique():
        first = pd.read_parquet(TRACKER / f"{source}_original.parquet")
        first = first.drop(columns="checkpoint").rename(
            columns={"step": "checkpoint", "target": "area"}
        )
        first = first[first.area.isin(d.area.unique())].assign(source=source)
        parts.append(first.assign(change=100 * first.change, true_change=100 * first.true_change))
    methods = other_methods(d.source.unique())
    parts.append(methods[methods.area.isin(d.area.unique())])
    out = pd.concat(parts, ignore_index=True)[[*key, "seed", "system", "change", "true_change"]]
    return out.assign(error=(out.change - out.true_change).abs(), part=part_of(out))


def part_of(d):
    return np.where(d.area == OVERALL, "whole", "subject")


def accuracy(d):
    """Error, slope of true on estimated, and the error of the same random questions for both."""
    g = d.assign(part=part_of(d), e=(d.change - d.true_change).abs(),
                 r=(d.random - d.true_change).abs(), none=d.true_change.abs(),
                 s=(d.step - d.true_step).abs()).groupby(["part", "source", "k"])  # fmt: skip
    out = g[["none", "r", "e", "s"]].mean()
    out["slope"] = g.apply(lambda x: np.polyfit(x.change, x.true_change, 1)[0])
    return out.rename(columns={"none": "no change", "r": "random", "e": "updated", "s": "step"})


def directions(d, change="change", truth="true_change"):
    """Share of changes with the right direction by the size of the true one, in percent."""
    d = d[d[truth] != 0]
    right = 100 * (np.sign(d[change]) == np.sign(d[truth]))
    size = pd.cut(d[truth].abs(), SIZES)
    return right.groupby([part_of(d), d.source, d.k, size], observed=True).mean().unstack()


def calls(d, kind=""):
    """Calls since the base (kind "") or since the checkpoint before ("step_"), in percent: how many
    are made, how many are wrong (wrong direction, or within the run noise), how often the interval
    holds the truth, and how many changes of twice the run noise are found."""
    noise = 100 * np.where(d.area == OVERALL, WHOLE_NOISE, NOISE)
    truth = d.true_change if not kind else d.true_step
    sign = d[f"{kind}call"].map({"up": 1, "down": -1}).fillna(0)
    changed, same, size = sign != 0, d[f"{kind}call"] == "no change", truth.abs()
    clear = size >= 2 * noise
    flags = pd.DataFrame(
        {"part": part_of(d), "source": d.source, "k": d.k, "changed": changed,
         "wrong": changed & (sign * truth <= noise), "none": same,
         "none wrong": same & (size > noise),
         "inside": truth.between(d[f"{kind}low"], d[f"{kind}high"]), "clear": clear,
         "found": changed & (sign * truth > 0) & clear}
    )  # fmt: skip
    n = flags.groupby(["part", "source", "k"]).sum()
    cases = flags.groupby(["part", "source", "k"]).size()
    return pd.DataFrame({
        "up or down %": n.changed / cases, "wrong of them %": n.wrong / n.changed,
        "no change %": n.none / cases, "wrong of them % ": n["none wrong"] / n.none,
        "interval holds truth %": n.inside / cases, "clear changes": n.clear / 100,
        "found %": n.found / n.clear,
    }).mul(100)  # fmt: skip


def team_tables(d, runs, k=500, seed=0):
    """One table per run of our own, as a user of the system sees it."""
    (OUT / "team").mkdir(parents=True, exist_ok=True)
    d, runs = (x[(x.source == "team_pro") & (x.k == k) & (x.seed == seed)] for x in (d, runs))
    for run, g in d.groupby("run"):
        r = runs[runs.run == run].set_index("checkpoint")
        whole = g[g.area == OVERALL].set_index("checkpoint")
        out = pd.DataFrame({"checkpoint": r.model, "average score": whole.score,
                            "change": whole.change, "call": whole.call, "step": whole.step,
                            "step call": whole.step_call, "index": r["index"],
                            "index change": r.index_change})  # fmt: skip
        for i in (1, 2, 3):
            out[f"dimension {i}: {r[f'd{i} is'].iloc[0]}"] = r[f"d{i}"]
        for area in PRO_SUBJECTS:
            a = g[g.area == area].set_index("checkpoint")
            for name, column in (("score", "score"), ("change", "change"), ("call", "call"),
                                 ("step", "step"), ("step call", "step_call")):  # fmt: skip
                out[f"{area} {name}"] = a[column]
        out.round(1).to_csv(OUT / f"team/{run}.csv", index=False)


def main():
    sources = sys.argv[1:] or list(SOURCES)
    with ProcessPoolExecutor(4) as workers:
        parts = list(workers.map(reports, sources))
    d, runs = (pd.concat(p, ignore_index=True) for p in zip(*parts, strict=True))
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "rows.parquet", index=False)
    runs.to_parquet(OUT / "runs.parquet", index=False)
    if "team_pro" in sources:
        team_tables(d, runs)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("error in points\n", accuracy(d).round(2))
    print("\nright direction by true size, since the parent, %\n", directions(d).round(0))
    print("\nright direction of steps, %\n", directions(d, "step", "true_step").round(0))
    print("\ncalls since the parent\n", calls(d).round(1))
    long = d[d.groupby(CASE).checkpoint.transform("max") > 0]
    if len(long):
        print("\ncalls since the checkpoint before\n", calls(long, "step_").round(1))
    c = compared(d)
    c.to_parquet(OUT / "compared.parquet", index=False)
    errors = c.groupby(["part", "system", "source"]).error.mean().unstack()
    print("\n200 questions, error in points\n", errors.round(2))
    index = runs.groupby(["source", "k"]).apply(index_error)
    print("\nerror of the index and the average, % of assuming no change\n", index.round(0))


def index_error(r):
    """Units differ, so errors are divided by the mean size of the true changes."""
    share = {n: 100 * (r[f"{n}_change"] - r[f"true_{n}_change"]).abs().mean()
             / r[f"true_{n}_change"].abs().mean() for n in ("index", "average")}  # fmt: skip
    return pd.Series(share)


if __name__ == "__main__":
    main()
