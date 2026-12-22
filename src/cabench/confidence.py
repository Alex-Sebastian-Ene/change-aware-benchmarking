"""How sure a model is of each answer, from the log-likelihoods it gave every option.

The evaluation (cabench.evaluation, and the ablation test bed's scoring) stores, for each
question, the log-likelihood of each option (`ll`) next to the option the model picked
(`pred`) and the right one (`answer`). Renormalising over the options turns those into a
probability for each option, p_i = exp(ll_i) / sum_j exp(ll_j): the model's belief that
option i is the answer, given that one of them is. From that, per answer:

- `p_pred`: the probability of the option the model picked;
- `p_answer`: the probability of the right option;
- `p_max`: the largest probability. In the exam format the pick is the most likely option,
  so it equals `p_pred`. In the training format the pick is the highest log-likelihood per
  character while p comes from the total, so the two can differ;
- `margin`: the largest probability minus the second largest;
- `entropy`: the entropy of p in nats, and `entropy_norm` the same divided by log(number of
  options), so 0 is certain and 1 is uniform whatever the number of options;
- `brier`: the squared distance between p and the right answer's one-hot vector (0 to 2);
- `log_mass`: log of sum_i exp(ll_i), the probability the model put on the options before
  renormalising. In the exam format the options are single letters scored as the next
  token, so exp(log_mass) is the share of that token's probability that went to an option
  letter at all.

`calibration` summarises a set of answers: accuracy against mean confidence, expected
calibration error and the mean Brier score.
"""

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from scipy.stats import entropy

CONFIDENCE_COLUMNS = ("n_options", "p_pred", "p_answer", "p_max", "margin", "entropy",
                      "entropy_norm", "brier", "log_mass")


def option_confidence(ll, pred, answer) -> pd.DataFrame:
    """Confidence measures for each answer (see the module docstring), one row per question.

    `ll` holds each question's option log-likelihoods (sequences, which may differ in length
    between questions), `pred` and `answer` the picked and the right option's index.
    """
    ll = pd.Series(list(ll))
    pred, answer = np.asarray(pred, dtype=np.int64), np.asarray(answer, dtype=np.int64)
    n = ll.map(len).to_numpy()
    out = pd.DataFrame(index=range(len(ll)), columns=list(CONFIDENCE_COLUMNS), dtype=float)
    out["n_options"] = n
    for k in np.unique(n):
        rows = np.flatnonzero(n == k)
        x = np.stack(ll.iloc[rows].to_numpy()).astype(np.float64)
        p = np.exp(log_softmax(x, axis=1))
        first = np.arange(len(rows))
        second, top = np.sort(p, axis=1)[:, -2:].T
        h = entropy(p, axis=1)
        out.loc[rows, "p_pred"] = p[first, pred[rows]]
        out.loc[rows, "p_answer"] = p[first, answer[rows]]
        out.loc[rows, "p_max"] = top
        out.loc[rows, "margin"] = top - second
        out.loc[rows, "entropy"] = h
        out.loc[rows, "entropy_norm"] = h / np.log(k)
        out.loc[rows, "brier"] = (p ** 2).sum(axis=1) - 2 * p[first, answer[rows]] + 1
        out.loc[rows, "log_mass"] = logsumexp(x, axis=1)
    return out


def calibration(confidence, correct, bins: int = 10) -> dict:
    """Accuracy, mean confidence and expected calibration error for a set of answers.

    `confidence` is the probability of the picked option (`p_pred`). The expected calibration
    error is the gap between accuracy and mean confidence in `bins` equal-width bins of
    confidence, averaged with each bin weighted by its share of the answers.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    hit = np.asarray(correct, dtype=np.float64)
    which = np.minimum((conf * bins).astype(np.int64), bins - 1)
    gap = 0.0
    for b in np.unique(which):
        inside = which == b
        gap += inside.mean() * abs(hit[inside].mean() - conf[inside].mean())
    return {"questions": int(len(conf)), "accuracy": float(hit.mean()),
            "confidence": float(conf.mean()), "ece": float(gap)}
