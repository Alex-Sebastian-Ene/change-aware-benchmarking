import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cabench.design import parameter_context
from cabench.track import capability_targets, learn_prior_both_ways, run_problem

BENCHMARK = np.repeat(["maths", "code", "facts"], [600, 300, 150])


@pytest.fixture(scope="module")
def small_run():
    """A run of 6 checkpoints that slowly improves, a bank of other models, and the `run` dict that
    question selections take (cabench.question_selection), as in test_track.

    Returns:
        (run, base answers, checkpoints' answers, bank's answers). run has no "rng": add one per
        test. Its ground truth says maths moved most and facts not at all.
    """
    rng = np.random.default_rng(0)
    n = len(BENCHMARK)
    alpha, beta = rng.lognormal(-0.3, 0.3, (n, 1)), rng.normal(size=n)
    ctx = parameter_context(rng.normal(size=(40, 1)), alpha, beta)
    codes = pd.factorize(BENCHMARK)[0]
    uniform = rng.random(n)  # shared, so a model and its child agree on most questions

    def answers(ability):
        mixed = np.where(rng.random(n) < 0.15, rng.random(n), uniform)
        return (mixed < expit(alpha[:, 0] * ability - beta)).astype(float)

    pairs = []
    for _ in range(12):
        ability = rng.normal()
        parent, child = answers(ability), answers(ability + rng.normal(0.1, 0.3))
        pairs.append((parent, child, *(run_problem(y, ctx, codes) for y in (parent, child))))
    base = answers(0)
    checkpoints = np.array([answers(a) for a in np.linspace(0.1, 0.6, 6)])
    bank = np.array([answers(a) for a in rng.normal(size=30)])

    def ask(t, asked):
        """Checkpoint t's answers to `asked`."""
        return checkpoints[t][asked]

    run = {
        "problem": run_problem(base, ctx, codes), "prior": learn_prior_both_ways(pairs),
        "strata": codes, "targets": capability_targets(BENCHMARK), "k": 60,
        "n_checkpoints": len(checkpoints), "ask": ask,
        "ground_truth": np.tile([0.2, 0.03, 0.0], (len(checkpoints), 1)),
    }  # fmt: skip
    return run, base, checkpoints, bank
