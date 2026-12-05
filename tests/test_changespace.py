import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

pytest.importorskip("sklearn")

from cabench.changespace import (  # noqa: E402
    before_answers,
    change_panel,
    combine,
    correction_inputs,
    error_scale,
    fit_correction,
)
from cabench.pairs import pair_problem  # noqa: E402


def toy_problem(n_items=300, seed=0):
    rng = np.random.default_rng(seed)
    alpha, beta = rng.normal(1, 0.3, (n_items, 1)), rng.normal(size=n_items)
    y_parent = (rng.random(n_items) < expit(alpha[:, 0] * 0.3 - beta)).astype(float)
    y_child = (rng.random(n_items) < expit(alpha[:, 0] * 0.8 - beta)).astype(float)
    codes = np.arange(n_items) % 4
    theta_train = rng.normal(size=(50, 1))
    problem = pair_problem(y_parent, y_child, alpha, beta, theta_train, codes, 4)
    n = problem["n_base"]
    return problem, (np.zeros(n), np.ones(n))


def test_change_panel_is_nested_stratified_and_beats_random_items():
    problem, prior = toy_problem()
    strata = np.repeat([0, 1], [200, 100])
    weight = np.ones(300)
    panel = change_panel(problem, prior, 60, [weight], strata, scales=(1,))
    assert len(set(panel)) == 60
    assert (panel[:20] == change_panel(problem, prior, 20, [weight], strata, scales=(1,))).all()
    share = np.sqrt([200, 100]) / np.sqrt([200, 100]).sum()
    assert np.abs(np.bincount(strata[panel]) - 60 * share).max() <= 1

    p = before_answers(problem, prior)
    w = p * (1 - p)
    g = (w / 300) @ problem["X"]

    def variance(items):
        X = problem["X"][items]
        return g @ np.linalg.inv((X.T * w[items]) @ X + np.diag(prior[1])) @ g

    rng = np.random.default_rng(0)
    others = [variance(rng.choice(300, 60, replace=False)) for _ in range(50)]
    assert variance(panel) < min(others)


def test_combine_trusts_the_unbiased_estimate_more_for_large_changes():
    rng = np.random.default_rng(2)
    estimate = rng.normal(0, 5, 4000)
    a, b = error_scale(estimate, rng.normal(0, 1, 4000) * (0.5 + 0.3 * np.abs(estimate)))
    assert abs(a / 0.4 - 1) < 0.2 and abs(b / 0.24 - 1) < 0.2  # E|normal| = 0.8 sd
    model = {"scale": (a, b), "sample": 4.0, "fresh": 0.1, "range": 10.0}
    learned = np.array([0.0, 5.0, 10.0, 40.0])
    change, expected = combine(learned, learned + 1, 2.0, model)
    moved = change - learned
    assert moved[0] < 0.05 and (np.diff(moved) > 0).all() and moved[3] > 0.9
    assert (expected < np.sqrt(2 / np.pi) * 2).all()  # better than the unbiased one alone


def test_random_answers_that_the_correction_has_used_are_not_counted_twice():
    rng = np.random.default_rng(4)
    n = 3000
    truth, noise = rng.normal(0, 4, n), rng.normal(0, 3, n)
    rows = pd.DataFrame(
        {"estimate": rng.normal(0, 0.1, n), "se": 1.0, "asked_change": truth + noise,
         "learned_rate": 0.1, "forgot_rate": 0.1, "parent_score": 50.0, "true_change": truth,
         "unbiased": truth + noise, "unbiased_se": 3.0, "lineage": rng.integers(0, 40, n)}
    )  # fmt: skip
    model = fit_correction(rows)
    assert model["fresh"] < 0.35  # the forest already weighs these answers as well as it can
    other = rows.assign(unbiased=truth + rng.normal(0, 3, n))  # answers it has not seen
    assert fit_correction(other)["fresh"] > 0.8


def test_correction_removes_a_learned_bias():
    rng = np.random.default_rng(3)

    def pairs(n):
        truth = rng.normal(0, 4, n)
        return pd.DataFrame(
            {
                "estimate": 0.5 * truth + rng.normal(0, 0.5, n),  # shrunk by half
                "se": 0.5,
                "asked_change": truth + rng.normal(0, 3, n),
                "learned_rate": 0.1,
                "forgot_rate": 0.1,
                "parent_score": 50.0,
                "unbiased": truth + rng.normal(0, 3, n),
                "unbiased_se": 3.0,
                "true_change": truth,
                "lineage": rng.integers(0, 40, n),
            }
        )

    train, test = pairs(600), pairs(1000)
    model = fit_correction(train)
    learned = test.estimate + model["forest"].predict(correction_inputs(test))
    change = combine(learned.to_numpy(), test.unbiased.to_numpy(), test.unbiased_se, model)[0]
    error = np.abs(change - test.true_change)
    assert error.mean() < 0.75 * (test.estimate - test.true_change).abs().mean()
