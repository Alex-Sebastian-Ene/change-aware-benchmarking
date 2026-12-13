"""Flip maps and flip strata for the pair protocol.

A helper module, imported by run_flip_strata.py; it writes nothing. Input: the test-bed package
(`variants.csv`, `excluded.csv`, `responses_mmlu.npz`, `mmlu_efficbench_items.csv`).

A question's flip propensity for a base = share of that base's stage 1-2 test-bed variants whose
correctness on it differs from the base's (leave-ladder-out for test-bed pairs). Strata: "never
flipped" (propensity 0), quintiles of the rest, and an "unmapped" stratum for protocol items the
test bed excluded. Allocation a_h ~ W_h * sqrt(p_h + FLOOR), the unmapped stratum at the mean
propensity. `TestbedMaps` uses run_own_pairs, which reads the mode from argv, so it imports it
when a map is built; `strata` and `allocate` need no mode (power_flip_strata_finetunes.py uses
`strata`).
"""

import numpy as np
import pandas as pd

FLOOR = 0.005
MAPPED_BASES = {"qwen2.5-1.5b-base": "qwen2.5-1.5b", "qwen2.5-7b-base": "qwen2.5-7b"}


class TestbedMaps:
    """Test-bed stage 1-2 flip indicators on a dataset's protocol items (item_idx order)."""

    def __init__(self, item_idx):
        import run_own_pairs as op  # reads the mode from argv

        variants, _, correct, names, mapping = op.testbed_answers()
        column = pd.Series(np.arange(len(mapping)), index=mapping.item_idx.to_numpy())
        where = column.reindex(np.asarray(item_idx)).to_numpy()
        self.mapped = ~np.isnan(where)
        row = {n: i for i, n in enumerate(names)}
        self.flips, self.ladders = {}, {}
        for base, group in variants.groupby("base"):
            b = correct[row[f"{base}-base"]]
            light = group[group.stage.isin([1, 2])]
            F = np.stack([correct[row[n]] != b for n in light.name])  # variants x tb items
            full = np.zeros((len(F), len(item_idx)), dtype=bool)
            full[:, self.mapped] = F[:, where[self.mapped].astype(int)]
            self.flips[base], self.ladders[base] = full, light.ladder.to_numpy()
        self.variants = variants.set_index("name")

    def propensity(self, base, leave_ladder=None):
        """Flip propensity per protocol item; NaN where the test bed has no answer."""
        keep = self.ladders[base] != leave_ladder
        p = self.flips[base][keep].mean(0)
        p[~self.mapped] = np.nan
        return p


def cross_lineage(D_train):
    """Propensity from other lineages' pairs: share of training pairs that flip on each item."""
    return (np.asarray(D_train) != 0).mean(0)


def strata(p):
    """(labels, W, allocation shares a, mean propensity per stratum) for a propensity vector."""
    unmapped = np.isnan(p)
    never = ~unmapped & (p == 0)
    rest = ~unmapped & ~never
    edges = np.quantile(p[rest], [0.2, 0.4, 0.6, 0.8]) if rest.any() else np.array([])
    labels = np.where(never, 0, 1 + np.searchsorted(edges, np.nan_to_num(p), side="right"))
    labels = np.where(unmapped, 6, labels)
    _, labels = np.unique(labels, return_inverse=True)  # drop empty strata
    H = labels.max() + 1
    W = np.bincount(labels, minlength=H) / len(p)
    fill = np.nanmean(p)
    ph = np.array([np.nan_to_num(p[labels == h], nan=fill).mean() for h in range(H)])
    a = W * np.sqrt(ph + FLOOR)
    return labels, W, a / a.sum(), ph


def allocate(k, a, sizes):
    """n_h: at least 2 per stratum (n_h <= N_h), then k * a_h rounded by largest remainder.

    None when k < 2 H.
    """
    H = len(a)
    if k < 2 * H:
        return None
    target = k * np.asarray(a, dtype=float)
    n = np.minimum(np.full(H, 2), sizes)
    while n.sum() < k:  # one question at a time to the stratum furthest below its target
        gap = np.where(n < sizes, target - n, -np.inf)
        n[np.argmax(gap)] += 1
    return n
