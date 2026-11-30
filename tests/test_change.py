import numpy as np
import pandas as pd
import pytest

from cabench.change import bh_q, mcnemar_p, paired


@pytest.mark.parametrize("b,c,want", [  # scipy.stats.binomtest(min(b, c), b + c, 0.5).pvalue
    (3, 10, 0.092285), (40, 55, 0.150518), (0, 0, 1.0), (120, 80, 0.005685), (7, 7, 1.0),
])
def test_mcnemar_p_is_the_exact_binomial_test(b, c, want):
    assert mcnemar_p(b, c) == pytest.approx(want, abs=1e-6)


def test_bh_q_values():
    q = bh_q(pd.Series([0.01, 0.04, 0.03, 0.5], index=list("abcd")))
    assert q.round(4).to_dict() == {"a": 0.04, "b": 0.0533, "c": 0.0533, "d": 0.5}


def test_paired_change_counts_both_directions():
    base = np.array([1, 1, 0, 0, 1, 0, 1, 0], bool)
    mine = np.array([1, 0, 1, 1, 1, 0, 1, 1], bool)
    r = paired(base, mine, np.arange(8), np.array([0, 9, 2, 9, 4, 5, 6, 9]))
    assert (r["base_only_right"], r["model_only_right"]) == (1, 3)
    assert r["change"] == 0.25 and r["low"] < 0.25 < r["high"]
    assert r["answers_changed"] == 3 / 8 and r["p"] == pytest.approx(0.625)
