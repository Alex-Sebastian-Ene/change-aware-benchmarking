"""Change detection across checkpoints using a fixed anchor item set and paired tests.

Core objective 5. Owner: S. Ene.

The paired statistics here compare two models answering the same questions: the change in
accuracy with a 95% interval, how many answers changed, and McNemar's exact test, with
Benjamini-Hochberg q-values for many comparisons at once. They give the true change that the
ablation test bed (cabench.testbed) and the fine-tune evaluation (scripts/finetune/
eval_report.py) report, against which a detector is checked.
"""

import math

import numpy as np
import pandas as pd

Z95 = 1.959964


def mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p: a binomial test of min(b, c) out of b + c at 1/2."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    log_half = n * math.log(0.5)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + log_half) for i in range(k + 1))
    return min(1.0, 2 * tail)


def bh_q(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values."""
    order = p.sort_values()
    m = len(order)
    q = (order * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return q.reindex(p.index)


def paired(base_ok: np.ndarray, model_ok: np.ndarray, base_pred, model_pred) -> dict:
    """Change in accuracy from one model to another on the same questions.

    With b questions only the first model gets right and c only the second, of n, the change
    is (c - b) / n, with the paired normal 95% interval: variance ((b + c) / n - change^2) / n.
    """
    n = len(base_ok)
    b = int((base_ok & ~model_ok).sum())
    c = int((~base_ok & model_ok).sum())
    change = (c - b) / n
    se = math.sqrt(max((b + c) / n - change ** 2, 0) / n)
    return {"n": n, "base_accuracy": base_ok.mean(), "accuracy": model_ok.mean(),
            "change": change, "low": change - Z95 * se, "high": change + Z95 * se,
            "base_only_right": b, "model_only_right": c,
            "answers_changed": float(np.mean(np.asarray(base_pred) != np.asarray(model_pred))),
            "p": mcnemar_p(b, c)}
