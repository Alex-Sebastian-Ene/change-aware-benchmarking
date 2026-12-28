"""Print the tracker's error, signed error and share recovered at every stage, for each selection,
and save its final estimates

Reads replay_tracker.py's files for a source, adds the tracker's last two stages (look back and
final), then prints, for each selection at the 5 tracker stages (IRT estimate, unbiased check
= the random check, checkpoint alone = the forest weighed against the random check, look back,
final (subjects together)):
1. error per subject, grouped by size of the true change
2. signed error per subject, grouped by size of the true change
3. share recovered on large changes (over 8 points), gains and drops
4. signed error on large changes, by scenario (Built) or base model and kind of damage (Ladders)
5. error on the whole score
6. the random check's median standard error on large changes

Measures:
- error: mean |estimate - truth|
- signed error: mean of (estimate - truth) x sign(truth). Negative = the change comes out too small
- share recovered: sum of estimate x sign(truth) / sum of |truth|. 100% = full size on average

Run: uv run --group irt --group matrix python scripts/irt/adaptive_report.py <source> [selection]
Options: selector names (default: static & random), save=1 to also write the final estimates

Writes to results/irt/adaptive/estimate_results/ (with save=1):
- <source>_<selection>_tracker_final.parquet: every subject's final estimate, 95% interval, call
  and true change at every checkpoint, in points
"""

import sys

import numpy as np
import pandas as pd
from pro_data import PRO_SUBJECTS
from pro_steps import reported
from replay_tracker import OUT
from tracker import RUN, as_live

from cabench.areas import area_report, learn_areas, table

STAGES = {
    "estimate": "IRT estimate",
    "unbiased": "unbiased check",
    "change": "checkpoint alone",
    "look_back": "look back",
    "final": "final (subjects together)",
}  # column: stage name, in the tracker's order
BANDS = [0, 2, 4, 8, 16, 100]  # size of the true change, in points
BIG = 8  # a "large" change, in points
WHOLE = "overall"
SKIP = "mmlu_pro"  # the same as overall on MMLU-Pro alone


def add_full_stack(rows, past):
    """Add the tracker's last two stages, as pro_steps.py adds them to tracker.py's rows

    Args:
        rows: one selection's replayed rows (replay_tracker.py), all folds
        past: the training pairs' rows of the same folds (the _past file), what cabench.areas
            learns from
    Returns:
        rows, sorted by run, target and checkpoint + `look_back` and `final`
        - `look_back`: the estimate after looking back over the run's earlier checkpoints
        - `final`: after the subjects borrow from each other
    """
    parts = []
    for fold, mine in rows.groupby("fold"):
        mine = mine.sort_values([*RUN, "target", "step"], ignore_index=True)
        live = as_live(mine).sort_index()
        learned = learn_areas(past[past.fold == fold], PRO_SUBJECTS)
        parts.append(mine.assign(look_back=live.change, final=reported(live, learned)))
    return pd.concat(parts, ignore_index=True)


def tracker_final(rows, past):
    """The tracker's answer for every subject and the whole score, as it would report it

    For every run, seed and checkpoint: the final estimate with its 95% interval and call, since
    the base and since the checkpoint before, next to the true change

    Args:
        rows: one selection's replayed rows (replay_tracker.py), all folds
        past: the training pairs' rows of the same folds (the _past file)
    Returns:
        A table in points, one row per fold, run, seed, checkpoint and subject ("overall" = whole
        score). Columns:
        - estimate: the tracker's final estimate of the change since the base
        - low, high: its 95% interval
        - call: up, down, no change or not sure
        - step_estimate, step_low, step_high, step_call: the same, for the change since the
          checkpoint before
        - true_change: the real change since the base
        - true_step: the real change since the checkpoint before
    """
    parts = []
    for fold, mine in rows.groupby("fold"):
        mine = mine.sort_values([*RUN, "target", "step"], ignore_index=True)
        live = as_live(mine).sort_index()
        learned = learn_areas(past[past.fold == fold], PRO_SUBJECTS)
        names = learned["names"]
        for (run, seed), one in live.groupby(["run", "seed"]):
            report = area_report(one, learned)[0]  # checkpoint by checkpoint
            truth = table(one, "step", names, "true_change")  # checkpoints x subjects
            true_step = truth - truth.shift(1, fill_value=0)  # the first step is since the base
            report = report.rename(
                columns={"checkpoint": "step", "area": "subject", "change": "estimate",
                         "step": "step_estimate"}
            )  # fmt: skip
            report = report.drop(columns="score")
            report["true_change"] = 100 * truth.stack().to_numpy()
            report["true_step"] = 100 * true_step.stack().to_numpy()
            parts.append(report.assign(fold=fold, run=run, seed=seed))
    out = pd.concat(parts, ignore_index=True)
    first = ["fold", "run", "seed", "step", "subject"]
    rest = []
    for column in out.columns:
        if column not in first:
            rest.append(column)
    return out[first + rest]


def load(source, selections):
    """Every selection's replayed rows, one row per stage, in points

    Args:
        source: the source's name
        selections: selection names
    Returns:
        A table with one row per selection, stage, run, seed, checkpoint and target. Columns:
        selection, stage, estimate and truth (points), part ("subject" or "whole"), band, 
        direction ("gain" or "drop"), scenario and random_se (the random answers' standard error,
        points)
        
    """
    parts = []
    for selection in selections:
        rows = pd.read_parquet(OUT / f"{source}_{selection}.parquet")
        past = pd.read_parquet(OUT / f"{source}_{selection}_past.parquet")
        rows = add_full_stack(rows, past)
        rows = rows[rows.target != SKIP]
        for column, stage in STAGES.items():
            parts.append(
                pd.DataFrame(
                    {
                        "selection": selection,
                        "stage": stage,
                        "estimate": 100 * rows[column],
                        "truth": 100 * rows.true_change,
                        "target": rows.target,
                        "run": rows.run,
                        "base": rows.base,
                        "random_se": 100 * rows.unbiased_se,
                    }
                )  # fmt: skip
            )
    d = pd.concat(parts, ignore_index=True)
    d["part"] = np.where(d.target == WHOLE, "whole", "subject")
    d["band"] = pd.cut(d.truth.abs(), BANDS, include_lowest=True)
    d["direction"] = np.where(d.truth > 0, "gain", "drop")
    d["scenario"] = d.run.str.split(" | ", regex=False).str[0]
    d["damage"] = [damage_kind(run, base) for run, base in zip(d.run, d.base, strict=True)]
    return d


def damage_kind(run, base):
    """A ladder's kind of damage, read off its name

    Args:
        run: the ladder's name, eg "qwen2.5-7b-random_head-s201"
        base: its base model, eg "qwen2.5-7b-base"
    Returns:
        The kind - band_neuron, noise, random_head, random_neuron or targeted_neuron,
        or "" for a run that is not a ladder
    """
    prefix = base.removesuffix("-base") + "-"
    return run.removeprefix(prefix).split("-")[0] if run.startswith(prefix) else ""


def measures(g):
    """Error, signed error and share recovered of a group of rows

    Args:
        g: rows with `estimate` and `truth` (points)
    Returns:
        One value per measure: rows, error, signed error, share recovered (%)
    """
    miss = g.estimate - g.truth
    sign = np.sign(g.truth)
    return pd.Series({
        "rows": len(g),
        "error": miss.abs().mean(),
        "signed error": (miss * sign).mean(),
        "share recovered %": 100 * (g.estimate * sign).sum() / g.truth.abs().sum(),
    })  # fmt: skip


def side_by_side(d, by, measure):
    """One measure per group, with a column for every selection and stage

    Args:
        d: load's table
        by: the columns to group the rows by, eg ["band"]
        measure: one of measures' names
    Returns:
        A table: one row per group, columns (stage, selection)
    """
    t = d.groupby([*by, "stage", "selection"], observed=True).apply(measures)[measure]
    t = t.unstack(["stage", "selection"])
    return t.reindex(columns=list(STAGES.values()), level=0).round(2)


def save_tracker_final(source, selections):
    """Write tracker_final of every selection to <source>_<selection>_tracker_final.parquet

    Args:
        source: the source's name
        selections: selection names
    """
    for selection in selections:
        rows = pd.read_parquet(OUT / f"{source}_{selection}.parquet")
        past = pd.read_parquet(OUT / f"{source}_{selection}_past.parquet")
        path = OUT / f"{source}_{selection}_tracker_final.parquet"
        tracker_final(rows, past).to_parquet(path, index=False)
        print(f"wrote {path}")


def main():
    source, *arguments = sys.argv[1:]
    selections, save = [], False
    for argument in arguments:
        if argument == "save=1":
            save = True
        else:
            selections.append(argument)
    selections = selections or ["static", "random"]
    if save:
        save_tracker_final(source, selections)
    d = load(source, selections)
    subject, big = d[d.part == "subject"], d[(d.part == "subject") & (d.truth.abs() > BIG)]
    pd.set_option("display.width", 200)

    print(f"{source}: {', '.join(selections)}. Points. Last 3 stages favour static.\n")
    print("1. Error per subject, by size of the true change")
    print(side_by_side(subject, ["band"], "error").to_string(), "\n")
    print("2. Signed error per subject, by size of the true change (negative = too small)")
    print(side_by_side(subject, ["band"], "signed error").to_string(), "\n")
    print(f"3. Large changes (over {BIG} points) per subject: share recovered %, gains and drops")
    print(side_by_side(big, ["direction"], "share recovered %").to_string(), "\n")
    if d.run.str.contains(" | ", regex=False).all():  # only built runs have scenarios
        print("4. Large changes per subject by scenario: signed error")
        print(side_by_side(big, ["scenario", "direction"], "signed error").to_string(), "\n")
    elif (d.damage != "").all():  # ladders: by base model and kind of damage
        print("4. Large changes per subject by base and kind of damage: signed error")
        print(side_by_side(big, ["base", "damage"], "signed error").to_string(), "\n")
    print("5. Whole score: error")
    print(side_by_side(d[d.part == "whole"], ["part"], "error").to_string(), "\n")
    noise = big[big.stage == "IRT estimate"].groupby("selection").random_se.median().round(2)
    print("6. Median standard error of the random answers, large changes per subject (points)")
    print(noise.to_string())


if __name__ == "__main__":
    main()
