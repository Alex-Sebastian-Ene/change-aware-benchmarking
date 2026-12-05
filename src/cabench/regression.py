"""A second opinion on a checkpoint's change: kernel ridge regression on a bank of other models.

Owners: A. Vijaykrishnan, A. Chitnis.

It learns from fully evaluated models how the answers to the asked questions go with the scores on
all of them, and reads the checkpoint's scores off its own answers. It knows no item parameters, so
its errors have little to do with those of the parent-conditioned IRT model. The regression is the
one of mRMR++ (Bowyer, Locatelli and Cao 2026), with centred answers and a kernel scaled by the
number of questions. The questions are the tracker's and not mRMR's.

The base model is one more model in that bank, with scores that are known and not predicted
(predicted_changes). So a checkpoint that answers like its base gets a change of nearly zero, and
the further it moves away, the less the base counts. Without this, near-copies of a base got the
regression's own error as their change.

add_regression puts the change into the tracker's rows. cabench.changespace gives it to the learned
correction, which decides how far to trust it.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

RIDGE = 0.05  # chosen on development runs; 0.01 to 0.3 give errors within 2% of each other
COLUMNS = ("regression",)


def regress(bank, scores, answers, ridge=RIDGE):
    """(predicted scores, covariance of their errors up to a factor) of new models.

    bank is models x asked questions, scores models x targets and answers the new models' rows."""
    centre, middle = bank.mean(0), scores.mean(0)
    bank, answers = bank - centre, answers - centre
    kernel, across, own = (
        (a @ b.T / bank.shape[1] + 1) ** 2
        for a, b in ((bank, bank), (answers, bank), (answers, answers))
    )
    kernel[np.diag_indices_from(kernel)] += ridge
    weights = cho_solve(cho_factor(kernel, lower=True), across.T)
    return weights.T @ (scores - middle) + middle, own - across @ weights


def predicted_changes(bank, scores, answers, base_answers, base_scores):
    """One checkpoint's changes of the scores since its base, whose scores are known."""
    (child, base), error = regress(bank, scores, np.array([answers, base_answers]))
    near = error[0, 1] / error[1, 1]  # how much of the base's miss the checkpoint shares
    return child - base_scores + near * (base_scores - base)


def add_regression(rows, bank, y_base, answers, panel, samples, targets):
    """track.checkpoint_rows' rows with the regression's estimate of every change.

    bank is models x questions, all answered, and has no model related to the run's. If the base
    has not answered every question (NaN), its scores (`parent_score`) are the regression's too."""
    weights = np.column_stack([w / w.sum() for w in targets.values()]).astype(bank.dtype)
    scores, known = bank @ weights, np.flatnonzero(np.isfinite(y_base))
    if len(known) == len(y_base):
        start = y_base @ weights
    else:
        start = regress(bank[:, known], scores, y_base[None, known])[0][0]
    found = []
    for y, sample in zip(answers, samples, strict=True):
        asked = np.r_[panel, sample]
        found.append(predicted_changes(bank[:, asked], scores, y[asked], y_base[asked], start))
    at = rows.target.map({t: j for j, t in enumerate(targets)}).to_numpy()
    values = np.array(found)[rows.step.to_numpy(), at]
    return rows.assign(regression=values, parent_score=start[at])
