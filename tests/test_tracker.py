"""The parts of the tracker that are only in scripts/irt/tracker.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))

import tracker  # noqa: E402

from cabench.design import parameter_context  # noqa: E402


@pytest.fixture
def rows(monkeypatch):
    """follow's rows of two runs with the same base and checkpoints, without a correction."""

    def uncorrected(rows, _):
        parts = {"learned": rows.estimate, "change": rows.estimate, "fresh": 1.0}
        return rows.assign(**parts, expected=0.02, learned_var=0.02**2, sample_var=0.03**2)

    monkeypatch.setattr(tracker, "correct_rows", uncorrected)
    rng, n, names = np.random.default_rng(0), 420, [f"m{i}" for i in range(40)]
    context = parameter_context(rng.normal(size=(30, 1)), np.ones((n, 1)), rng.normal(size=n))
    fold = {"Y": rng.integers(0, 2, (40, n)).astype(np.float32), "names": names,
            "area": np.resize(list(tracker.PRO_SUBJECTS), n), "context": context,
            "bank": np.arange(30), "runs": [(r, 0, "m30", names[31:]) for r in "ab"]}  # fmt: skip
    prior = np.zeros(17), np.full(17, 4.0)
    return tracker.follow(fold, (prior, {56: None}), [56], 1).assign(fold=0)


@pytest.mark.parametrize("source", ["team", "built_pro", "ladder_pro_final"])
def test_an_unknown_source_is_refused(source):
    with pytest.raises(ValueError, match="unknown source"):
        tracker.folds_of(source)


def test_runs_from_one_base_get_their_own_questions(rows):
    a, b = (rows[rows.run == run] for run in "ab")
    assert np.allclose(a.true_change, b.true_change)
    assert not np.allclose(a.estimate, b.estimate) and not np.allclose(a.random, b.random)


def test_looking_back_does_not_shrink_the_expected_error(rows):
    live = tracker.as_live(rows)
    assert not np.allclose(live.change, live.alone)
    assert (live.expected == 0.02).all()
