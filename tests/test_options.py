"""The option model on simulated log-probabilities, and its questions."""

import numpy as np
import pandas as pd
import pytest

from cabench.options import (
    LETTERS,
    Consensus,
    OptionBase,
    OptionModel,
    answered_right,
    bank_panel,
    centred,
    grid,
    learn_options,
)

N, STEP = 800, 0.125
ALL = {"overall": np.ones(N)}
HALF = {"half": np.arange(N) < N // 2}


def new_base(rng):
    """(log-probabilities, right options) of a base that knows some of N questions."""
    answer = rng.integers(0, 4, N)
    ll = rng.normal(0, 1.5, (N, LETTERS))
    ll[np.arange(N), answer] += 1.5
    ll[np.arange(LETTERS) >= rng.choice([4, 7, 10], N)[:, None]] = np.nan
    return np.round(ll / STEP) * STEP, answer


def new_child(rng, ll, answer, gain, heat=1.0):
    """A checkpoint: surer by heat, the right option up by gain, and noise."""
    child = heat * ll + rng.normal(0, 0.4, ll.shape)
    child[np.arange(N), answer] += gain
    return np.round(child / STEP) * STEP


def past(seed, double=1):
    """Two bases with five checkpoints each. double repeats those of the first."""
    rng, bases = np.random.default_rng(seed), []
    for family in ("a", "b"):
        ll, answer = new_base(rng)
        children = [new_child(rng, ll, answer, rng.normal(0, 0.7), rng.uniform(0.7, 1.3))
                    for _ in range(5)]  # fmt: skip
        bases.append((OptionBase(ll, answer), children * (double if family == "a" else 1), family))
    return bases


@pytest.fixture(scope="module")
def prior():
    return learn_options(past(0), {"a": 1, "b": 1})


@pytest.fixture(scope="module")
def tested(prior):
    ll, answer = new_base(np.random.default_rng(1))
    return ll, answer, OptionModel(OptionBase(ll, answer), prior)


def test_option_model_finds_a_known_change(tested):
    ll, answer, model = tested
    rng, before = np.random.default_rng(2), answered_right(ll, answer)
    found, raw, truth, var = [], [], [], []
    for gain in (-2, -1, -0.5, 0.5, 1, 2) * 3:
        child = new_child(rng, ll, answer, gain, 0.8)
        change = answered_right(child, answer) - before
        asked = rng.permutation(N)[:60]
        row = model.changes(child[asked], asked, ALL).iloc[0]
        found.append(row.change)
        var.append(row.variance)
        truth.append(change.mean())
        raw.append(change[asked].mean())
    found, raw, truth = np.array(found), np.array(raw), np.array(truth)
    assert np.ptp(truth) > 0.3  # the changes are large
    assert np.corrcoef(found, truth)[0, 1] > 0.99
    assert np.abs(found - truth).mean() < 0.5 * np.abs(raw - truth).mean()
    assert 0.3 < np.mean((found - truth) ** 2) / np.mean(var) < 3


def test_asked_questions_keep_their_real_answers(tested):
    ll, answer, model = tested
    child = new_child(np.random.default_rng(8), ll, answer, -1)
    truth = answered_right(child, answer) - answered_right(ll, answer)
    rows = model.changes(child, np.arange(N), ALL | HALF)
    assert rows.change.tolist() == pytest.approx([truth.mean(), truth[: N // 2].mean()])


def test_what_stands_where_no_option_exists_is_ignored(tested, prior):
    ll, answer, model = tested
    asked = np.arange(0, N, 20)
    child = new_child(np.random.default_rng(5), ll, answer, 1)[asked]
    missing = np.isnan(ll)
    assert (missing.sum(1) > 0).any()
    other = OptionModel(OptionBase(np.where(missing, -np.inf, ll), answer), prior)
    noise = np.where(missing[asked], 50.0, child)  # even if the checkpoint has a number there
    base, rows = model.base, model.changes(child, asked, ALL)
    np.testing.assert_allclose(base.moves(noise, asked), base.moves(child, asked))
    pd.testing.assert_frame_equal(rows, other.changes(child, asked, ALL))


def test_an_option_without_a_log_probability_is_an_error(tested):
    ll, _, model = tested
    broken = ll[:30].copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="no log-probability"):
        model.changes(broken, np.arange(30), ALL)


def test_the_first_letter_wins_a_tie(prior):
    assert answered_right(np.array([[1.0, 1.0, 0.0]] * 2), np.array([0, 1])).tolist() == [1, 0]
    # the same questions but for the letter of the right option, which ties with another one
    ll, _ = new_base(np.random.default_rng(6))
    ll[:200], ll[:200, :3] = -8, [2, 2, 0]
    answer = np.arange(N) % 2
    model = OptionModel(OptionBase(ll, answer), prior)
    # no letter and no question is noisier than another
    model.prior = {**prior, "tail": 0, "shape": (0 * prior["shape"][0], np.ones(LETTERS))}
    p = model.chances(np.zeros(model.base.X.shape[2]), 0 * prior["L"], np.full(ll.shape, 0.01))[0]
    # half a step of head start against the difference of two noises: ndtr(0.0625 / 0.1414)
    ahead, behind = p[:200:2].mean(), p[1:200:2].mean()
    assert ahead == pytest.approx(0.67, abs=0.02) and behind == pytest.approx(0.33, abs=0.02)


def test_the_grid_is_read_from_the_base():
    rng, answer = np.random.default_rng(9), np.zeros(N, dtype=int)
    ll, shift = rng.normal(0, 1.5, (N, LETTERS)), rng.normal(size=(N, 1))
    for step in (0.5, 0.25, 0.125, 0.0625):
        rounded = np.round(ll / step) * step + shift
        assert OptionBase(rounded.astype(np.float16), answer).step == step
    # options far below the best ones may be rounded more finely
    low = ll < ll.max(1, keepdims=True) - 2
    assert grid(np.where(low, np.round(ll * 32) / 32, np.round(ll * 8) / 8)) == 0.125


def test_chances_agree_with_simulated_noise(tested):
    _, answer, model = tested
    base, rng, sizes, n = model.base, np.random.default_rng(7), 4000, 60
    U, own = np.array([[1.0, 0.0]] * 5 + [[0.0, -1.0]] * 5), np.linspace(0.5, 1.5, LETTERS)
    model = OptionModel(base, {**model.prior, "shape": (U, own), "tail": 0.3})
    V = np.exp(0.3 * base.F[:, :, 0])
    d = base.X.shape[2]
    p = model.chances(np.zeros(d), np.zeros((d, d)), V)[0][:n]
    noise = rng.normal(size=(sizes, n, 2)) @ U.T + rng.normal(size=(sizes, n, LETTERS)) * own**0.5
    size = np.exp(np.sqrt(2 * 0.3) / 2 * rng.normal(size=(sizes, n, 1)))
    noise *= size / np.sqrt(np.mean(size**2)) * np.sqrt(V[:n])
    ll = np.where(base.ok[:n], base.level[:n] + noise, -np.inf)
    right = ll[:, np.arange(n), answer[:n]][..., None]
    ahead = np.sign(answer[:n, None] - np.arange(LETTERS)) * STEP / 2  # what an earlier letter has
    won = (right >= ll + ahead).all(-1).mean(0)
    assert np.abs(p - won).max() < 0.1 and np.abs(p - won).mean() < 0.025
    assert np.ptp(won) > 0.8


def test_a_copy_of_the_base_has_not_changed(tested):
    ll, _, model = tested
    asked = np.arange(0, N, 16)
    rows = model.changes(ll[asked], asked, ALL | HALF)
    assert rows.change.abs().max() < 0.005


def test_a_family_counts_in_the_prior_as_much_as_its_weight(prior):
    """Whatever its number of checkpoints."""
    alone = learn_options(past(0)[:1], {"a": 1})
    only, even = (
        learn_options(past(0), {"a": 3, "b": 0}),
        learn_options(past(0, 2), {"a": 3, "b": 3}),
    )
    for name in ("L", "gamma", "between", "tail"):
        np.testing.assert_allclose(only[name], alone[name], rtol=1e-6)
        np.testing.assert_allclose(even[name], prior[name], rtol=1e-6)


STRATA = np.repeat(np.arange(4), [90, 60, 40, 10])


def panel(k, like=3):
    """Every fourth question depends on ability, the others are coins."""
    rng = np.random.default_rng(0)
    p = np.where(np.arange(200) % 4 == 0, 1 / (1 + np.exp(-4 * rng.normal(size=(80, 1)))), 0.5)
    bank, weights = (rng.random((80, 200)) < p) * 1.0, [np.ones(200), STRATA == 0]
    return bank_panel(bank, bank[like], weights, STRATA, k, np.random.default_rng(0))


def test_a_panel_is_balanced_nested_and_telling():
    items = panel(100)
    assert len(set(items)) == 100
    assert np.bincount(STRATA[items]).tolist() == [30, 30, 30, 10]  # the smallest runs out
    assert (panel(20) == items[:20]).all() and (items[:20] % 4 == 0).mean() > 0.7
    assert set(panel(20, like=5)) != set(items[:20])  # it is made for the base


def test_a_panel_does_not_ask_the_same_thing_twice():
    # two kinds of questions, each asked 20 times over, and the first counts more for the score
    # (40 more, which count for nothing, only make the models differ)
    rng = np.random.default_rng(2)
    x, y = rng.permuted(np.tile([0.0, 1.0], (2, 50)), axis=1)
    bank = np.column_stack([x] * 20 + [y] * 20 + [rng.integers(0, 2, (100, 40))])
    weights = [np.repeat([4.0, 3.0, 0.0], [20, 20, 40])]
    items = bank_panel(bank, bank[0], weights, np.zeros(80, int), 2, rng)
    assert items[0] < 20 <= items[1] < 40


def test_a_panel_without_a_base_counts_all_models_the_same():
    """As a base does that is equally far from all of them."""
    rng = np.random.default_rng(0)
    bank = (rng.random((60, 300)) < rng.random((60, 1))).astype(np.float32)
    twice, strata = np.vstack([bank, 1 - bank]), np.arange(300) % 5
    weights = [np.ones(300)]
    alone = bank_panel(bank, None, weights, strata, 20, np.random.default_rng(1))
    assert len(set(alone)) == 20 and np.bincount(strata[alone]).tolist() == [4] * 5
    again = bank_panel(np.vstack([bank, bank]), None, weights, strata, 20, np.random.default_rng(1))
    assert alone.tolist() == again.tolist()
    assert len(bank_panel(twice, None, weights, strata, 20, np.random.default_rng(1))) == 20


def test_a_consensus_of_one_model_is_that_model():
    """But for the size of its log-probabilities, which is not comparable between models."""
    ll, answer = new_base(np.random.default_rng(3))
    ll = np.where(np.isfinite(ll), centred(ll, np.isfinite(ll)), np.nan)
    one, base = Consensus([ll], answer, np.zeros((N, 2))), OptionBase(ll, answer)
    np.testing.assert_allclose(one.level, base.level, atol=1e-9)
    np.testing.assert_allclose(one.X[..., :-2], base.X, atol=1e-5)
    assert one.X.shape[-1] == base.X.shape[-1] + 2 and not one.X[..., -2:].any()
    assert one.step == base.step == STEP and (one.right == base.right).all()


def test_a_very_sure_model_counts_no_more_in_a_consensus():
    rng = np.random.default_rng(4)
    ll, answer = new_base(rng)
    other = new_child(rng, ll, answer, 0, 0.5)
    plain, sure = (Consensus([ll, f * other], answer, np.zeros((N, 1))) for f in (1, 8))
    assert np.corrcoef(plain.level[plain.ok], sure.level[sure.ok])[0, 1] == pytest.approx(1)
    fewer = np.where(np.arange(LETTERS) == 0, np.nan, other)
    with pytest.raises(ValueError, match="same options"):
        Consensus([ll, fewer], answer, np.zeros((N, 1)))
