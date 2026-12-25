"""Random questions and the unbiased change that they give.

Owners: A. Vijaykrishnan, A. Chitnis.
"""

import numpy as np


def audit_order(strata, available, rng, n, power=0.5):
    """n random items from `available`, nested: every prefix is a stratified random sample.

    Each next item comes from the stratum furthest below its share, with shares in
    proportion to stratum size ** power (pairs.power_allocation's compromise), and items
    within a stratum in random order.
    """
    labels = np.unique(strata[available])
    pools = [rng.permutation(np.flatnonzero(available & (strata == h))) for h in labels]
    share = np.array([len(p) for p in pools], dtype=float) ** power
    share /= share.sum()
    taken, order = np.zeros(len(pools), dtype=int), []
    for t in range(min(n, available.sum())):
        deficit = (t + 1) * share - taken
        deficit[taken >= [len(p) for p in pools]] = -np.inf
        h = int(np.argmax(deficit))
        order.append(pools[h][taken[h]])
        taken[h] += 1
    return np.array(order, dtype=int)


def difference_change(y_child, y_parent, p, known, sample, strata, weight, p_parent=None):
    """(change, se) for target weights: known items exact, the rest predicted by p and
    corrected by the residuals on `sample`, a stratified random sample of the rest.

    p_parent predicts the parent too, if it has only answered the known items and the sample.

    A stratum with one sampled item takes its variance from all of the sample. One with none keeps
    its predictions, and is as uncertain as if one item had checked them."""
    p_parent = y_parent if p_parent is None else p_parent
    w = np.asarray(weight, dtype=float) / np.sum(weight)
    rest = ~known
    total = w[known] @ (y_child - y_parent)[known] + w[rest] @ (p - p_parent)[rest]
    miss = y_child - p - (y_parent - p_parent)
    r = w * miss
    pooled = miss[sample].var(ddof=1) if len(sample) > 1 else 0.0
    variance = 0.0
    for h in np.unique(strata[rest]):
        here = rest & (strata == h)
        size, s = here.sum(), sample[strata[sample] == h]
        v = r[s].var(ddof=1) if len(s) > 1 else pooled * np.mean(w[here] ** 2)
        if len(s) == 0:
            variance += size**2 * v
            continue
        total += size * r[s].mean()
        variance += size**2 * (1 - len(s) / size) * v / len(s)
    return total, np.sqrt(variance)
