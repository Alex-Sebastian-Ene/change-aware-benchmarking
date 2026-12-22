"""The tracker's stages (tracker.py) on k // 2 questions chosen by MBAT and the rest at random.

The tracker's own design with its fixed change panel swapped for MBAT (tracker_mbat.py): every
checkpoint first answers k // 2 questions that MBAT chooses from its own answers, then
k - k // 2 random ones from the rest, subject-stratified as the tracker's are and new at every
checkpoint. For training pairs and test runs alike:
- `estimate` and `se` are MBAT's posterior from all k answers;
- `unbiased` is cabench.sampling.difference_change: the adaptive half exact, the rest predicted
  by MBAT from the adaptive half alone, corrected by the residuals on the random half. The
  adaptive questions are fixed before the random ones are drawn, so it is unbiased given them;
- `pairs_estimate` is the tracker's own posterior on the same k questions, for comparison only.

paired=1 (tracker_mbat.py) also pairs the unbiased check: the rest is predicted as MBAT's
prediction for the checkpoint minus its prediction for the parent, and the random half corrects
the residual (child minus parent) minus (prediction minus parent prediction).

Run: python scripts/irt/tracker_mbat_half.py <source> [tracker.py options] [paired=1]
"""

import numpy as np
import tracker
import tracker_mbat as mbat
from scipy.special import expit

from cabench.regression import add_regression
from cabench.sampling import audit_order, difference_change

KS = [int(k) for k in mbat.OPTIONS["ks"].split(",")]
HALVES = sorted({k // 2 for k in KS})
mbat.K_LIST = sorted(set(KS) | set(HALVES))  # mbat.learn checks the ks against it
mbat.K_MAX = HALVES[-1]
mbat.choose.__defaults__ = (mbat.K_MAX,)  # MBAT chooses only the adaptive halves


def estimated(fold, prior, codes, targets, y_base, answers, k, rng, bank, problem=None):
    """tracker.estimated with k // 2 MBAT questions and k - k // 2 random ones per checkpoint."""
    y_base, answers = np.asarray(y_base, dtype=float), np.asarray(answers, dtype=float)
    keys = [(mbat.digest(y_base), mbat.digest(y)) for y in answers]
    if any(key not in fold["_mbat"] for key in keys):
        with mbat.LOCK:
            print("  MBAT: choosing for a checkpoint that was not prepared", flush=True)
            mbat.fill(fold, [(y_base, y) for y in answers], parallel=False)
    ctx, precision = fold["context"], fold["mbat"]["precision"]
    alpha, beta = ctx["alpha"], ctx["beta"]
    half = k // 2
    paths = [fold["_mbat"][key] for key in keys]
    adaptive = [path[0][:half] for path in paths]
    theta_half = np.array([path[1][half] for path in paths])
    samples = []
    for a in adaptive:
        available = np.ones(len(y_base), dtype=bool)
        available[a] = False
        samples.append(audit_order(codes, available, rng, k - half, 0.0))
    asked = np.array([np.r_[a, s] for a, s in zip(adaptive, samples, strict=True)])
    responses = np.take_along_axis(answers, asked, 1)
    mu = mbat.parent_ability(fold, y_base)
    p_parent = mbat.parent_prediction(fold, y_base) if mbat.PAIRED else None
    theta = mbat.map_theta(responses, asked, alpha, beta, mu, precision, theta_half)
    rows = mbat.mbat_rows(fold, problem, prior, y_base, answers, asked, theta, targets)
    before = expit(theta_half @ alpha.T - beta)  # MBAT's predictions before the random half
    names, checks = list(targets), []
    for t, (a, s) in enumerate(zip(adaptive, samples, strict=True)):
        y = np.full(len(y_base), np.nan)
        y[asked[t]] = answers[t][asked[t]]
        known = np.zeros(len(y_base), dtype=bool)
        known[a] = True
        checks += [
            difference_change(y, y_base, before[t], known, s, codes, targets[n], p_parent)
            for n in names
        ]
    rows["unbiased"], rows["unbiased_se"] = zip(*checks, strict=True)
    rows = add_regression(rows, bank, y_base, answers, mbat.EMPTY, list(asked), targets)
    return rows, mbat.EMPTY, list(asked)


if __name__ == "__main__":
    tracker.estimated, tracker.learn, tracker.follow = estimated, mbat.learn, mbat.follow
    tracker.main()
