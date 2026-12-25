import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from cabench.areas import (  # noqa: E402
    area_report,
    call,
    dimension_name,
    learn_areas,
    moved_alone,
)
from cabench.track import OVERALL  # noqa: E402

SIZES = {"maths": 300, "physics": 300, "history": 100, "law": 100}
NAMES = list(SIZES)
SHARES = np.array(list(SIZES.values())) / 800


def changes(n, rng):
    """True changes: everything moves, and the first two areas move together against the others."""
    both = rng.normal(0, 0.04, (n, 1)) * np.array([0.6, 0.8, 1.2, 1.4])
    return both + rng.normal(0, 0.02, (n, 1)) * np.array([1, 1, -1, -1])


def rows_of(truth, rng, key, noise=0.03):
    """What the tracker gives: noisy estimates of the areas and a better one of the whole."""
    n, parts = len(truth), []
    for j, name in enumerate([*NAMES, OVERALL]):
        t = truth @ SHARES if name == OVERALL else truth[:, j]
        sd = 0.008 if name == OVERALL else noise
        values = {"change": t + rng.normal(0, sd, n), "seen": t + rng.normal(0, 0.06, n)}
        parts.append(pd.DataFrame({key: range(n), "target": name, "true_change": t, **values}))
    return pd.concat(parts).assign(
        seen_var=0.06**2, parent_score=0.4, lineage=lambda d: d[key] % 20
    )


@pytest.fixture(scope="module")
def learned():
    rng = np.random.default_rng(0)
    return learn_areas(rows_of(changes(500, rng), rng, "pair"), SIZES, n_dims=2)


def test_areas_borrow_from_each_other_and_stay_on_the_diagonal(learned):
    rng = np.random.default_rng(1)
    truth = changes(2000, rng)
    rows = rows_of(truth, rng, "step")
    report, _ = area_report(rows, learned)
    for j, name in enumerate(NAMES):
        got = report[report.area == name].change.to_numpy() / 100
        alone = rows[rows.target == name].change
        assert np.abs(got - truth[:, j]).mean() < 0.75 * np.abs(alone - truth[:, j]).mean()
        assert abs(np.polyfit(got, truth[:, j], 1)[0] - 1) < 0.1
    whole = report[report.area == OVERALL].change.to_numpy() / 100
    assert np.allclose(whole, rows[rows.target == OVERALL].change)


def test_intervals_hold_the_truth_and_calls_are_rarely_wrong(learned):
    rng = np.random.default_rng(2)
    truth = changes(1500, rng)
    report, _ = area_report(rows_of(truth, rng, "step"), learned)
    report = report[report.area != OVERALL].sort_values(["checkpoint", "area"])
    true = pd.DataFrame(100 * truth, columns=NAMES)[sorted(NAMES)].to_numpy().ravel()
    inside = (report.low <= true) & (true <= report.high)
    assert 0.93 < inside.mean() < 0.97
    called = report.call.isin(["up", "down"]).to_numpy()
    wrong = np.where(report.call == "up", true <= 0, true >= 0)
    assert called.mean() > 0.1 and wrong[called].mean() < 0.02
    twins, _ = area_report(rows_of(0 * truth[:300], rng, "step"), learned)
    assert twins.call.isin(["up", "down"]).mean() < 0.01


def test_an_area_that_moves_on_its_own_is_found():
    """A loss that the other areas do not share, with and without enough answers to show it."""
    change = moved_alone(np.array([-0.01, -0.01]), -0.2, np.array([0.03, 0.15]) ** 2, 0.02**2)
    assert change[0] < -0.17 and change[1] > -0.06
    ordinary = moved_alone(np.array([0.02]), 0.06, 0.05**2, 0.02**2)
    assert abs(ordinary[0] - 0.02) < 0.005


def test_a_call_needs_the_whole_interval_beyond_the_noise():
    low, high = np.array([0.03, -0.09, -0.01, -0.01]), np.array([0.08, -0.03, 0.01, 0.05])
    assert list(call(low, high, 0.02)) == ["up", "down", "no change", "not sure"]


def test_dimensions_find_how_the_areas_move_together(learned):
    first, second = (dimension_name(d, NAMES, 2) for d in learned["dimensions"])
    assert first.startswith("everything, most of all law, history")
    assert set(second.split(" against ")[0].split(", ")) in (
        {"maths", "physics"},
        {"law", "history"},
    )


def test_steps_add_up_to_the_change_since_the_base(learned):
    rng = np.random.default_rng(3)
    report, moves = area_report(rows_of(changes(5, rng), rng, "step"), learned)
    total = report.groupby("area").step.sum()
    assert np.allclose(total, report[report.checkpoint == 4].set_index("area").change[total.index])
    assert moves.shape == (5, 2)


def run_of(alone, noise=0.02):
    """A run of eight checkpoints in which physics loses `alone` in the second half."""
    rng, truth = np.random.default_rng(3), np.zeros((8, 4))
    truth[4:, 1] = -alone
    rows = rows_of(truth, rng, "step", noise)
    rows["seen"] = rows.true_change + np.random.default_rng(4).normal(0, 0.02, len(rows))
    return rows.assign(seen_var=0.04**2), truth
