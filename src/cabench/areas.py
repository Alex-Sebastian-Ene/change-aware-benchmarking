"""What changed, by area: every subject of a benchmark against the base and the checkpoint before.

Owners: A. Vijaykrishnan, A. Chitnis.

cabench.track estimates the change of every area on its own. With 200 questions a subject of
MMLU-Pro gets 14, so most of what can be known about it comes from the other subjects. area_changes
takes the estimates of one checkpoint and uses three things that past fine-tunes show:

1. How true changes go together (biology and psychology move together, maths moves less) and how
   the estimates' misses do. With the covariances T of the former and M of the latter, the best
   linear guess of the changes is T (T + M)^-1 @ estimates. It shrinks an estimate only as far as
   past ones were wrong, so true against estimated change lies on the diagonal.
2. The whole benchmark is estimated more exactly than any area. The areas are moved so that their
   sum agrees with it, the uncertain ones most.
3. Now and then an area moves on its own, as it did in no past fine-tune. Step 1 would hide that. So
   an area whose random answers disagree by more than chance allows follows them.

How many questions a checkpoint gets, and in which areas, is not decided here: more random
questions in an area simply make its `seen` more exact.

area_report gives every checkpoint and area its change since the base and since the checkpoint
before, each with a 95% interval and a call. The interval comes from how wrong the same method was
on past fine-tunes. The call is up or down if the whole interval is beyond the run noise, no change
if it is inside it, and not sure otherwise.

The dimensions are the principal components of past true changes: the few ways in which the areas
of fine-tuned models move together.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from cabench.changespace import error_scale
from cabench.track import OVERALL

LEVEL = 0.95
# How far the same fine-tune with another seed lands, at most: smaller changes are not called
NOISE, WHOLE_NOISE = 0.02, 0.01
ALONE, ALONE_SIZE = 0.01, 0.15  # how often an area moves on its own, and typically how far
# Correlation of the misses of two neighbouring checkpoints, which share a panel. It is 0.4 to 0.7
# on development runs. With 0.6 or more, over 5% of the calls for a step were wrong.
SHARED = 0.5
COLUMNS = "change", "seen", "seen_var"


def table(rows, key, names, column):
    """rows x areas, in the order of names."""
    return rows.pivot(index=key, columns="target", values=column)[names]


def learn_rule(estimates, truth, shares):
    """How to turn the estimates of the areas and the whole (last column) into changes of the areas.

    shares are the areas' shares of the benchmark's questions."""
    misses = estimates - truth
    T, M = truth.T @ truth / len(truth), np.cov(misses.T)
    joint = (T @ np.linalg.inv(T + M))[:-1]
    left = (T[:-1] - joint @ T)[:, :-1]  # covariance of what the joint guess still misses
    to_whole = left @ shares / (shares @ left @ shares + np.mean(misses[:, -1] ** 2))
    return {"joint": joint, "to_whole": to_whole, "shares": shares, "usual": np.diag(left)}


def moved_alone(change, seen, seen_var, usual):
    """change, moved towards `seen`, an unbiased look at it with squared standard error seen_var, as
    far as it is likely that the area moved on its own. usual is the squared miss of change."""
    gap = seen - change
    ordinary, alone = usual + seen_var, ALONE_SIZE**2 + seen_var
    log_odds = (gap**2 * (1 / ordinary - 1 / alone) + np.log(ordinary / alone)) / 2
    chance = expit(log_odds + np.log(ALONE / (1 - ALONE)))
    return change + chance * ALONE_SIZE**2 / alone * gap


def shared_changes(rule, estimates):
    """Changes of the areas from all estimates together: checkpoints x areas."""
    change = estimates @ rule["joint"].T
    return change + np.outer(estimates[:, -1] - change @ rule["shares"], rule["to_whole"])


def area_changes(rule, estimates, seen, seen_var):
    """Changes of the areas, and of the whole as it was estimated: checkpoints x (areas + whole)."""
    change = shared_changes(rule, estimates)
    change = moved_alone(change, seen[:, :-1], seen_var[:, :-1], rule["usual"])
    return np.column_stack([change, estimates[:, -1]])


def learn_areas(past, sizes, n_dims=3):
    """What area_report needs, from the training pairs' rows for one k.

    past is changespace.fit_correction's `past` of every target and sizes the number of questions
    of every area. `misses` are the method's misses on pairs whose lineage it has not seen, each
    over the miss expected for a change of its size.
    """
    names, shares = [*sizes, OVERALL], np.array(list(sizes.values())) / sum(sizes.values())
    E, seen, seen_var = (table(past, "pair", names, c).to_numpy(float) for c in COLUMNS)
    T = table(past, "pair", names, "true_change")
    lineage = past.drop_duplicates("pair").set_index("pair").lineage[T.index]
    T, unseen = T.to_numpy(float), np.empty_like(E)
    for fit, out in GroupKFold(5).split(E, groups=lineage):
        rule = learn_rule(E[fit], T[fit], shares)
        unseen[out] = area_changes(rule, E[out], seen[out], seen_var[out])
    scale = np.array([error_scale(e, e - t) for e, t in zip(unseen.T, T.T, strict=True)])
    misses = (unseen - T) / (scale[:, 0] + scale[:, 1] * np.abs(unseen))
    directions = np.linalg.svd(T[:, :-1], full_matrices=False)[2][:n_dims]
    directions *= np.sign(directions.sum(1, keepdims=True))
    return {"names": names, "rule": learn_rule(E, T, shares), "scale": scale, "misses": misses,
            "dimensions": directions}  # fmt: skip


def interval(change, expected, misses, level=LEVEL):
    """(low, high) of the true change: past misses, scaled to the miss expected here."""
    worst, best = np.quantile(misses, [(1 + level) / 2, (1 - level) / 2])
    return change - expected * worst, change - expected * best


def call(low, high, noise):
    """up, down, no change or not sure, from where the interval lies against the run noise."""
    found = [low > noise, high < -noise, (low > -noise) & (high < noise)]
    return np.select(found, ["up", "down", "no change"], "not sure")


def dimension_name(direction, areas, n=3):
    """The areas that move most along a dimension, such as `physics, maths against law, history`."""
    areas, order = np.array(areas), np.argsort(-direction)
    top, bottom = ", ".join(areas[order[:n]]), ", ".join(areas[order[::-1][:n]])
    return f"everything, most of all {top}" if (direction > 0).all() else f"{top} against {bottom}"


def area_report(rows, learned):
    """(areas, dimensions) of one run, in points.

    rows are cabench.track.follow_run's. areas has a row per checkpoint and area, with its `score`,
    the `change` since the base and the `step` since the checkpoint before (since the base for the
    first one), each with its interval (`low`, `high`, `step_low`, `step_high`) and its call.
    dimensions has a row per checkpoint and dimension: how far an area typically moved along it.
    """
    names, misses = learned["names"], learned["misses"]
    looks = [table(rows, "step", names, c).to_numpy(float) for c in COLUMNS]
    change = area_changes(learned["rule"], *looks)
    base = table(rows, "step", names, "parent_score").to_numpy(float)
    expected = learned["scale"][:, 0] + learned["scale"][:, 1] * np.abs(change)
    before, wrong = (np.vstack([0 * v[:1], v[:-1]]) for v in (change, expected))
    step = change - before
    step_expected = np.sqrt(expected**2 + wrong**2 - 2 * SHARED * expected * wrong)
    parts = []
    for j, name in enumerate(names):
        noise = WHOLE_NOISE if name == OVERALL else NOISE
        low, high = interval(change[:, j], expected[:, j], misses[:, j])
        step_low, step_high = interval(step[:, j], step_expected[:, j], misses[:, j])
        part = {"checkpoint": range(len(change)), "area": name,
                "score": 100 * (base[:, j] + change[:, j]), "change": 100 * change[:, j],
                "low": 100 * low, "high": 100 * high, "call": call(low, high, noise),
                "step": 100 * step[:, j], "step_low": 100 * step_low, "step_high": 100 * step_high,
                "step_call": call(step_low, step_high, noise)}  # fmt: skip
        parts.append(pd.DataFrame(part))
    out = pd.concat(parts).sort_values("checkpoint", kind="stable", ignore_index=True)
    moves = 100 * change[:, :-1] @ learned["dimensions"].T / np.sqrt(len(names) - 1)
    labels = [dimension_name(d, names[:-1]) for d in learned["dimensions"]]
    return out, pd.DataFrame(moves, columns=labels).rename_axis("checkpoint")
