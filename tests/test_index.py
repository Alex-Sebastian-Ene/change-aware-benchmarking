import numpy as np

from cabench.index import capability, curve


def make_bank(n_draws=40, seed=0):
    """Four benchmarks of different difficulty and slope, with a little posterior spread."""
    rng = np.random.default_rng(seed)
    difficulty = np.array([90.0, 100, 105, 115]) + rng.normal(0, 0.2, (n_draws, 4))
    slope = np.array([0.1, 0.15, 0.05, 0.2]) * np.ones((n_draws, 1))
    return {"floor": np.array([0.0, 0.25, 0.5, 0.0]), "difficulty": difficulty, "slope": slope,
            "sigma": np.full((n_draws, 4), 0.03)}  # fmt: skip


def test_capability_recovers_the_index_behind_the_scores():
    bank, truth = make_bank(), np.array([85.0, 100, 120])
    scores = curve(truth, bank)
    assert np.abs(capability(scores, bank).mean(0) - truth).max() < 1.5
