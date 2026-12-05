"""A general capability index from estimated benchmark scores: one number for a checkpoint.

Owners: A. Vijaykrishnan, A. Chitnis.

The index is Epoch's ECI (Ho et al. 2025) on our own bank of models, with MMLU-Pro's subjects as
its benchmarks:

    normalised score = sigmoid(slope_b * (index - difficulty_b)), with Beta noise sigma_b

Slopes, difficulties and noise come from Epoch's official Bayesian fit on fully evaluated models
(scripts/irt/index_bank.py) and stay fixed for a new checkpoint. 100 is the average model of the
bank and 10 points are one standard deviation.
"""

import numpy as np
from scipy.special import betaln, expit

GRID = np.arange(30, 200, 0.5)  # index values; the flat prior stops at its ends
# A checkpoint's scores count as at least this far from 0 and 1. Epoch's fit, which the bank keeps,
# clips at 0.001, but open models often score at chance on hard benchmarks, and there a Beta turns a
# tiny change of the score into a large one of the index. 0.05 is the edge that Epoch uses to call a
# score informative for a domain index.
CLIP = 0.05


def normalise(scores, floor):
    """Scores with random guessing at 0 and all right at 1."""
    return np.clip((scores - floor) / (1 - floor), 0, 1)


def capability(scores, bank):
    """Posterior mean of the index, draws x rows.

    scores is (rows, benchmarks), or (draws, rows, benchmarks) with one set per draw of the bank.
    bank holds floor (benchmarks) and draws x benchmarks arrays difficulty, slope and sigma.
    """
    y = np.clip(normalise(scores, bank["floor"]), CLIP, 1 - CLIP)
    y = np.broadcast_to(y, (len(bank["slope"]), *y.shape[-2:]))
    out = np.empty(y.shape[:2])
    for s, scores_s in enumerate(y):
        slope, difficulty, sigma = (bank[n][s] for n in ("slope", "difficulty", "sigma"))
        mu = np.clip(expit(slope * (GRID[:, None] - difficulty)), 1e-6, 1 - 1e-6)
        kappa = 1 / (4 * sigma**2) - 1
        a, b = mu * kappa, (1 - mu) * kappa
        log_p = np.log(scores_s) @ (a - 1).T + np.log1p(-scores_s) @ (b - 1).T - betaln(a, b).sum(1)
        p = np.exp(log_p - log_p.max(1, keepdims=True))
        out[s] = p @ GRID / p.sum(1)
    return out


def curve(index, bank):
    """The score every benchmark's curve gives at each index: rows x benchmarks."""
    slope, difficulty = bank["slope"].mean(0), bank["difficulty"].mean(0)
    return bank["floor"] + (1 - bank["floor"]) * expit(slope * (index[:, None] - difficulty))
