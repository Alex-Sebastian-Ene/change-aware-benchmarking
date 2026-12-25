import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

pytest.importorskip("sklearn")

from cabench.changespace import correction_inputs  # noqa: E402
from cabench.regression import add_regression, regress  # noqa: E402


def bank(n_models, n_items, rng):
    """Answers of models with an ability for each half of the questions, mostly shared."""
    theta = rng.normal(0, 1, (n_models, 1)) + rng.normal(0, 0.4, (n_models, 2))
    ability = np.repeat(theta, n_items // 2, axis=1)
    return (rng.random((n_models, n_items)) < expit(ability - rng.normal(0, 2, n_items))) * 1.0


def test_it_reads_the_scores_of_new_models_from_a_few_answers():
    rng = np.random.default_rng(0)
    Y, halves = bank(700, 2000, rng), np.eye(2)[np.repeat([0, 1], 1000)] / 1000
    known, new, asked = Y[:600], Y[600:], rng.choice(2000, 60, replace=False)
    predicted = regress(known[:, asked], known @ halves, new[:, asked])[0]
    error = np.abs(predicted - new @ halves).mean()
    raw = np.column_stack([new[:, asked[asked < 1000]].mean(1), new[:, asked[asked > 999]].mean(1)])
    assert error < 0.9 * np.abs(raw - new @ halves).mean()


def test_the_rows_get_changes_per_checkpoint_and_target():
    rng = np.random.default_rng(1)
    Y = bank(403, 400, rng)
    base, checkpoints = Y[400], Y[401:]
    targets = {"first": np.repeat([1.0, 0], 200), "overall": np.ones(400)}
    rows = pd.DataFrame(
        [(t, n) for t in range(2) for n in targets], columns=["step", "target"], index=[3, 1, 2, 0]
    )
    samples = [np.arange(100, 400, 3), np.arange(101, 400, 3)]
    out = add_regression(rows, Y[:400], base, checkpoints, np.arange(0, 100, 2), samples, targets)
    truth = [(checkpoints[t] - base) @ targets[n] / targets[n].sum() for t, n in rows.to_numpy()]
    assert np.abs(out.regression - truth).max() < 0.12
    again = add_regression(rows, Y[:400], base, np.array([base, base]), np.arange(0, 100, 2),
                           samples, targets)  # fmt: skip
    assert np.allclose(again.regression, 0)


def test_the_correction_sees_how_far_it_is_from_the_irt_estimate():
    names = ("estimate", "se", "asked_change", "learned_rate", "forgot_rate", "parent_score")
    rows = pd.DataFrame({n: [0.1] for n in names})
    assert "regression" not in correction_inputs(rows)
    assert np.allclose(correction_inputs(rows.assign(regression=0.15)).regression, 0.05)
