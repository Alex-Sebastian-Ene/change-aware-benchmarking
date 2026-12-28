"""What a checkpoint's confidence in a few asked questions says about its answers to all the others.

Owners: A. Vijaykrishnan, A. Chitnis.

A multiple-choice model gives every option a log-probability and answers with the largest. The base
has done so on all questions, the checkpoint only on those it was asked. bank_panel chooses
questions that tell much about it.
The model is a regression of how far the checkpoint's log-probabilities have moved from the base's:

    move of option j of question i = shift of i + X_ij @ b + sqrt(V_ij) * noise_ij

X is made from the base's log-probabilities (OptionBase): the checkpoint may be more or less
sure, like some letters more, or favour the right option. b has a prior learned from past
checkpoints of other bases (learn_options), and so have V, how much the noise of the options goes
together, and how uneven it is between questions. The chance that the right option comes out on top
is then P(right) of every question, which OptionModel.changes turns into the change of every target.

"""

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri, softmax
from scipy.stats import qmc

LETTERS = 10  # columns of every array of log-probabilities, NaN or -inf where there is no option
SCALES = (0.1, 0.3, 1, 3, 10)  # of the prior's covariance: a checkpoint moves little or much
DRAWS = 32  # of the noise of a question
TAIL = 2  # widens the past spread of the noise between questions, chosen on development runs
CANDIDATES = 4000  # questions that a panel is chosen from
NEAR = 0.7  # how fast a bank model counts less, the less it answers like the base


def bank_panel(bank, y_base, weights, strata, k, rng):
    """k questions whose answers best predict the scores of the bank's models, most of all of those
    that answer like the base.

    bank is models x questions, all answered, and weights has the question weights of every score.
    The questions are chosen one at a time (a pivoted Cholesky of the bank's covariance), from the
    stratum with the fewest so far. So every stratum gets the same number, and any beginning is a
    panel too. A question's noise is the variance of its answer, p (1 - p). Another rng gives other
    CANDIDATES and so another panel. Without a base (y_base is None) every model of the bank counts
    the same."""
    w = np.ones(len(bank))
    if y_base is not None:
        gap = np.abs(bank - y_base.astype(bank.dtype)).mean(1)
        gap = gap - gap.min()
        w = np.exp(-gap / np.quantile(gap, 0.25) / NEAR)
    w = w / w.sum()
    pool = np.sort(rng.permutation(len(strata))[:CANDIDATES])
    root, X = np.sqrt(w)[:, None].astype(np.float32), bank[:, pool]
    S = bank @ np.column_stack([t / t.sum() for t in weights]).astype(np.float32)
    ease = w @ X
    X, S = (X - ease.astype(np.float32)) * root, (S - w @ S) * root
    S = S / np.sqrt((S**2).sum(0))
    noise = np.clip(ease * (1 - ease), 0.02, None)
    across, size = (X.T @ S).astype(float), (X**2).sum(0).astype(float)  # covariances, variances
    stratum, room = np.unique(strata[pool], return_inverse=True, return_counts=True)[1:]
    taken, free = np.zeros(len(room)), np.ones(len(pool), dtype=bool)
    chosen, A = [], np.zeros((len(pool), k))
    for t in range(k):
        least = np.argmin(np.where(taken < room, taken, np.inf))
        allowed = np.flatnonzero(free & (stratum == least))
        gain = (across[allowed] ** 2).sum(1) / (size[allowed] + noise[allowed])
        item = allowed[np.argmax(gain)]
        chosen.append(item)
        free[item] = False
        taken[least] += 1
        root_size = np.sqrt(size[item] + noise[item])
        A[:, t] = (X[:, item] @ X - A[:, :t] @ A[item, :t]) / root_size
        across -= np.outer(A[:, t], across[item] / root_size)
        size -= A[:, t] ** 2
    return pool[chosen]


def centred(a, ok):
    """a minus its mean over the options that exist, 0 for the others."""
    a = np.where(ok, a, 0)
    return np.where(ok, a - a.sum(1, keepdims=True) / ok.sum(1, keepdims=True), 0)


def grid(ll):
    """How finely the log-probabilities are rounded where it matters, between the two best options:
    a power of two. Scoring in bfloat16 rounds to 1/8 where the logits lie between 16 and 32, and
    twice as finely below, so ties are common."""
    second, top = np.sort(np.where(np.isfinite(ll), ll, -np.inf), 1)[:, -2:].T
    gap = (top - second)[top - second > 0.01]  # less is what storing them in float16 adds
    return 2.0 ** np.round(np.log2(np.quantile(gap, 0.02)))


def answered_right(ll, answer):
    """1 where the likeliest option, the first letter of equals, is the right one."""
    return (np.nanargmax(ll, -1) == answer).astype(float)


class OptionBase:
    """What a base's log-probabilities (questions x LETTERS) and the right options say in advance.

    X (questions x LETTERS x features) is how an option may move, F what its noise depends on, step
    how wide the grid is that a checkpoint's will lie on too."""

    def __init__(self, ll, answer):
        ll, n = np.asarray(ll, dtype=float), np.arange(len(answer))
        self.ok, self.answer, self.right = np.isfinite(ll), answer, answered_right(ll, answer)
        self.level, size, self.step = centred(ll, self.ok), self.ok.sum(1), grid(ll)
        letters = np.arange(LETTERS)
        is_right = letters == answer[:, None]
        full = np.where(self.ok, ll, -30.0)
        top = full.max(1)
        margin = full[n, answer] - np.where(is_right, -np.inf, full).max(1)
        spread = np.log(np.sqrt((self.level**2).sum(1) / size) + 0.1)

        place = centred(letters, self.ok)
        lean = ((self.level * place).sum(1) / (place**2).sum(1))[:, None]  # towards late letters
        parts = [lean * place, lean * place**2 / 5]
        parts += [self.level, np.minimum(self.level, 0) ** 2 / 5, 3 * softmax(full, 1)]
        parts += [letters == j for j in letters]
        for v in (spread - spread.mean(), top - top.mean(), (size - 8) / 4):
            parts.append(self.level * v[:, None])  # some questions may change more than others
        parts += [is_right * v[:, None] for v in (np.ones(len(n)), margin / 2, np.abs(margin) / 2)]
        self.X = np.stack([centred(p, self.ok) for p in parts], -1).astype(np.float32)

        gap = np.where(self.ok, top[:, None] - full, 0)
        of_question = [np.log(0.3 + np.abs(margin)), top, spread]
        of_option = [np.log(0.3 + gap), gap, gap == 0, np.minimum(gap, 0.5)]
        F = np.stack(np.broadcast_arrays(*(v[:, None] for v in of_question), *of_option), -1)
        self.F = F - F[self.ok].mean(0)

    def moves(self, ll, items=slice(None)):
        """How far the options of these questions have moved, without a shift of all of them."""
        ok = self.ok[items]
        if not np.isfinite(ll[ok]).all():
            raise ValueError("an option of the base has no log-probability")
        return centred(np.asarray(ll, dtype=float), ok) - self.level[items]


class Consensus(OptionBase):
    """What several other models say on average, in the place of the base of a model without one.

    lls has the log-probabilities of every one of them on the same questions. Each is centred and
    brought to the same spread first, so that a very sure model does not count more. traits
    (questions x any number) says what is known of the questions, such as how hard they are for
    public models: a model may favour the right option more where these are high. Without them the
    chosen questions of bank_panel mislead, since strong models do better on them than on others."""

    def __init__(self, lls, answer, traits):
        lls = [np.asarray(ll, dtype=float) for ll in lls]
        ok = np.isfinite(lls[0])
        if any((np.isfinite(ll) != ok).any() for ll in lls):
            raise ValueError("the models do not have the same options")
        levels = [centred(ll, ok) for ll in lls]
        spreads = np.array([level[ok].std() for level in levels])
        shared = np.exp(np.log(spreads).mean())
        mean = sum(level * shared / s for level, s in zip(levels, spreads, strict=True)) / len(lls)
        super().__init__(np.where(ok, mean, np.nan), answer)
        self.step = float(np.median([grid(ll) for ll in lls]))  # the average has no grid itself
        is_right = np.arange(LETTERS) == answer[:, None]
        more = [centred(is_right * t[:, None], ok) for t in np.asarray(traits, dtype=float).T]
        self.X = np.concatenate([self.X, np.stack(more, -1).astype(np.float32)], -1)


def noise_slopes(F, z, ridge):
    """How the log of the squared noise z goes with F, by ridge regression."""
    t = np.log(z**2 + 1e-3)
    return np.linalg.solve(F.T @ F + ridge, F.T @ (t - t.mean()))


def noise_shape(S):
    """(loadings, own variances) of the options' noise from the covariance S of centred residuals.

    Whole ends of the alphabet move together: noise = loadings @ two factors + own."""
    P = np.eye(LETTERS) - 1 / LETTERS
    S, own = P @ S @ P, np.ones(LETTERS)
    of_own = P**2  # the diagonal of P @ diag(own) @ P is of_own @ own
    for _ in range(200):
        size, axes = np.linalg.eigh(S - P @ np.diag(own) @ P)
        U = axes[:, -2:] * np.sqrt(np.maximum(size[-2:], 0))
        own = np.linalg.solve(of_own, np.maximum(np.diag(S) - (U**2).sum(1), 0.02))
        own = np.maximum(own, 0.05)
    return U, own


def whitener(ok, V, shape):
    """H (questions x LETTERS x LETTERS): H @ noise has unit variance in every direction but the
    shift of all options, which it removes. What does not exist becomes 0."""
    U, own = shape
    A = np.where(ok, np.sqrt(V), 0)[:, :, None] * U
    cov, n = A @ A.transpose(0, 2, 1), range(LETTERS)
    cov[:, n, n] += np.where(ok, own * V, 1.0)
    inverse = np.linalg.inv(cov) * (ok[:, :, None] & ok[:, None])
    one = inverse.sum(2)
    W = inverse - one[:, :, None] * one[:, None] / one.sum(1)[:, None, None]
    size, axes = np.linalg.eigh(W)
    return (axes * np.sqrt(np.maximum(size, 0))[:, None]) @ axes.transpose(0, 2, 1)


def whiten(H, y):
    return (H @ y[..., None])[..., 0]


def past_slopes(base, moves, gamma):
    """How the noise of every child of a base depends on F, given a first idea gamma of it."""
    ok = base.ok
    x, F, w = base.X[ok].astype(float), base.F[ok], np.exp(-base.F[ok] @ gamma)
    fit = np.linalg.solve((x.T * w) @ x + 5 * np.eye(x.shape[1]), x.T * w)
    ridge, out = 1e-3 * len(F) * np.eye(F.shape[1]), []
    for y in moves:
        e = y[ok] - x @ (fit @ y[ok])
        out.append(noise_slopes(F, e / np.sqrt(np.mean(e**2)), ridge))
    return out


def past_moments(base, moves, gamma, shape):
    """For every child of a base: b b' in units of its noise, how uneven the noise is between
    questions, how it goes together between options, and how its slopes differ from gamma."""
    ok, n, V = base.ok, len(base.ok), np.exp(base.F @ gamma)
    H, full, free = whitener(ok, V, shape), ok.all(1), ok.sum(1) - 1
    HX = (H @ base.X).reshape(n * LETTERS, -1)
    inverse = np.linalg.inv(HX.T @ HX + 5 * np.eye(HX.shape[1]))
    ridge, out = 1e-2 * n * np.eye(base.F.shape[2]), []
    for y in moves:
        b = inverse @ (HX.T @ whiten(H, y).ravel())
        e = np.where(ok, y - base.X @ b, 0)
        size = (whiten(H, e) ** 2).sum(1)
        noise = size.sum() / free.sum()
        z = e / np.sqrt(V * noise)
        slopes = noise_slopes(base.F[ok], z[ok], ridge)
        uneven = max(np.log(size / noise / free + 1e-3).var() - 0.25, 0)
        together = z[full].T @ z[full] / full.sum()
        out.append((np.outer(b, b) / noise, uneven, together, np.outer(slopes, slopes)))
    return out


def learn_options(past, weights):
    """The prior, from past checkpoints of other bases: past is a list of (OptionBase, [the
    log-probabilities of each of its checkpoints], family), weights {family: how much it counts}.

    L is the second moment of b in units of the noise, gamma how the noise depends on F, `between`
    how much that differs between checkpoints, `tail` how uneven the noise is between questions, and
    `shape` how it goes together between options (noise_shape)."""
    past = [(base, [base.moves(ll) for ll in children], family) for base, children, family in past]
    order = np.repeat([family for *_, family in past], [len(moves) for _, moves, _ in past])
    names = np.unique(order)
    share = np.array([weights[f] for f in names], dtype=float)
    share /= share.sum()

    def average(values):
        """Over the checkpoints of a family, then over the families."""
        values = np.array(values)
        return np.tensordot(share, np.array([values[order == f].mean(0) for f in names]), 1)

    gamma = np.zeros(past[0][0].F.shape[2])
    for _ in range(3):
        gamma = average([s for base, moves, _ in past for s in past_slopes(base, moves, gamma)])
    shape = np.zeros((LETTERS, 1)), np.ones(LETTERS)
    for turn in range(3):
        found = [m for base, moves, _ in past for m in past_moments(base, moves, gamma, shape)]
        L, tail, together, between = (average(values) for values in zip(*found, strict=True))
        if turn < 2:
            shape = noise_shape(together)
    L = 0.7 * L + 0.3 * np.diag(np.diag(L)) + 1e-6 * np.eye(len(L))  # surer of sizes than of pairs
    return {"L": L, "gamma": gamma, "between": between, "tail": float(tail), "shape": shape}


def coefficients(X, y, free, L):
    """(b, its covariance, noise variance) from whitened moves y of the asked questions.

    X is questions x LETTERS x features and free the number of options less one. The prior of b is
    N(0, s noise L), averaged over the SCALES s by how well they explain y. It is fitted twice: a
    question that moved oddly in the first fit tells less in the second (Student's t, 5 degrees)."""
    x, u, P = X.reshape(-1, X.shape[2]).astype(float), y.ravel(), np.linalg.inv(L)
    trust, n = np.ones(len(X)), free.sum() + 2
    for _ in range(2):
        w = np.repeat(trust, LETTERS)
        A, r, total = (x.T * w) @ x, x.T @ (w * u), (w * u * u).sum()
        C = np.linalg.inv(A + P / np.array(SCALES)[:, None, None])
        b = C @ r
        rss = total - b @ r + 1
        evidence = np.linalg.slogdet(C)[1] - len(L) * np.log(SCALES) - n * np.log(rss)
        share = softmax(evidence / 2)
        noise, mean = share @ rss / n, share @ b
        odd = ((y - X @ mean) ** 2).sum(1) / noise
        trust = (5 + free) / (5 + odd)
        trust /= trust.mean()
    return mean, np.tensordot(share * rss / n, C, 1), noise


TABLE = ndtr((np.arange(4097) - 2048) / 400).astype(np.float32)


def normal(a):
    """The normal distribution function, from a table: fast, and exact to 0.001."""
    return TABLE[(np.clip(a, -5.1, 5.1) * 400 + 2048.5).astype(np.int32)]


class OptionModel:
    """The option model of a base, ready to read any of its checkpoints. prior is learn_options'."""

    def __init__(self, base, prior):
        self.base, self.prior, n = base, prior, len(base.ok)
        self.V = np.exp(base.F @ prior["gamma"])
        self.H = whitener(base.ok, self.V, prior["shape"])
        self.HX = (self.H @ base.X).astype(np.float32)
        # the same draws for every checkpoint: the right option's own noise, the factors, the size
        size = prior["shape"][0].shape[1] + 2
        u = qmc.Sobol(size, seed=0).random(DRAWS)[None]
        u = (u + np.random.default_rng(0).random((n, 1, size))) % 1
        self.draws = ndtri(np.clip(u, 1e-4, 1 - 1e-4)).astype(np.float32)

    def changes(self, ll, asked, targets):
        """One row per target: `change`, the change since the base, and `variance`, its variance,
        from the checkpoint's log-probabilities on the asked questions, in their order.

        How its noise depends on F is its own, the past one corrected by what is seen here. Asked
        questions keep their real answers. targets is {target: question weights}."""
        base, prior = self.base, self.prior
        y, X, ok, F = base.moves(ll, asked), base.X[asked], base.ok[asked], base.F[asked]
        free = ok.sum(1) - 1
        b, _, noise = coefficients(self.HX[asked], whiten(self.H[asked], y), free, prior["L"])
        z, F = (y - X @ b) / np.sqrt(noise * self.V[asked]), F - F[ok].mean(0)
        ridge = 10 * np.linalg.inv(prior["between"] + 1e-6 * np.eye(F.shape[2]))
        V = self.V * np.exp(base.F @ noise_slopes(F[ok], z[ok], ridge))
        H = whitener(ok, V[asked], prior["shape"])
        b, C, noise = coefficients(H @ X, whiten(H, y), free, prior["L"])
        p, slopes = self.chances(b, C, noise * V)
        known, rows = p.copy(), []
        known[asked] = answered_right(ll, base.answer[asked])
        for target, weight in targets.items():
            w = weight / weight.sum()
            g = w @ slopes
            variance = g @ C @ g + (w**2 * p * (1 - p)).sum()
            rows.append((target, w @ (known - base.right), variance))
        return pd.DataFrame(rows, columns=["target", "change", "variance"])

    def chances(self, b, C, V):
        """(P(right), its slopes in b): how often the right option comes out on top of the others.

        Given the noise of the right option, the factors and the size of the noise, the others are
        independent, so only these are drawn."""
        base, (U, own), z = self.base, self.prior["shape"], self.draws
        n, g = np.arange(len(V)), base.answer
        mean, sd, letter = base.level + base.X @ b, np.sqrt(V), np.arange(LETTERS)
        rival = base.ok & (letter != g[:, None])
        # the first letter wins a tie, which gives it a head start of half a step
        lead = mean[n, g][:, None] - mean + np.where(letter > g[:, None], 1, -1) * base.step / 2
        x = base.X[n, g].astype(float)
        right_sd = np.sqrt(own[g] * V[n, g] + np.maximum((x @ C * x).sum(1), 0))
        along = (U[g] * sd[n, g][:, None])[:, None] - U * sd[:, :, None]  # the factors, in lead
        each = np.sqrt(own) * sd  # a rival's own noise, the unit of what follows
        lead = np.where(rival, lead / each, 99).astype(np.float32)  # no rival: always beaten
        along = np.where(rival[..., None], along / each[..., None], 0).astype(np.float32)
        up = np.where(rival, right_sd[:, None] / each, 0).astype(np.float32)
        size = np.exp(np.sqrt(TAIL * self.prior["tail"]) / 2 * z[:, :, -1])
        size = (np.sqrt((size**2).mean(1, keepdims=True)) / size).astype(np.float32)
        half, p, more = DRAWS // 2, np.zeros(len(n)), np.zeros(len(n))
        for start in range(0, len(n), 500):  # small parts stay in the fast memory
            q = slice(start, start + 500)
            a = lead[q, None] * size[q, :, None] + z[q, :, :1] * up[q, None]
            a += z[q, :, 1:-1] @ along[q].transpose(0, 2, 1)
            won = normal(a).prod(2)
            p[q] = won.mean(1)
            more[q] = normal(a[:, :half] + 0.1 * up[q, None]).prod(2).mean(1)
            more[q] -= won[:, :half].mean(1)
        close = softmax(np.where(rival, -1.7 * lead / sd, -np.inf), 1)  # the likely winner else
        slope = (more / 0.1 / right_sd)[:, None]
        return p, slope * (x - np.einsum("ij,ija->ia", close, base.X))
