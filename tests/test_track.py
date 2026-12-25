import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

pytest.importorskip("sklearn")

from cabench.design import infer_theta, parameter_context  # noqa: E402
from cabench.sampling import audit_order, difference_change  # noqa: E402
from cabench.track import (  # noqa: E402
    OVERALL,
    ask_base,
    attend,
    capability_targets,
    checkpoint_rows,
    correct_rows,
    fit_ability,
    follow_run,
    learn_corrections,
    learn_prior_both_ways,
    questions,
    run_attention,
    run_problem,
    smooth_run,
)

BENCHMARK = np.repeat(["maths", "code", "facts"], [600, 300, 150])


@pytest.fixture(scope="module")
def world():
    """A run of 12 checkpoints that slowly improves, and pairs to learn the prior from."""
    rng = np.random.default_rng(0)
    n = len(BENCHMARK)
    alpha, beta = rng.lognormal(-0.3, 0.3, (n, 1)), rng.normal(size=n)
    theta = rng.normal(size=(40, 1))
    ctx = parameter_context(theta, alpha, beta)
    codes = pd.factorize(BENCHMARK)[0]
    uniform = rng.random(n)  # shared, so a model and its child agree on most questions

    def answers(ability):
        mixed = np.where(rng.random(n) < 0.15, rng.random(n), uniform)
        return (mixed < expit(alpha[:, 0] * ability - beta)).astype(float)

    pairs = []
    for _ in range(12):
        ability = rng.normal()
        parent, child = answers(ability), answers(ability + rng.normal(0.1, 0.3))
        pairs.append((parent, child, *(run_problem(y, ctx, codes) for y in (parent, child))))
    prior = learn_prior_both_ways(pairs)
    base = answers(0)
    run = np.array([answers(a) for a in np.linspace(0.05, 0.8, 12)])
    return run_problem(base, ctx, codes), prior, base, run, codes


def test_overall_counts_every_benchmark_the_same():
    targets = capability_targets(BENCHMARK)
    right = (BENCHMARK == "facts").astype(float)
    assert np.isclose(np.average(right, weights=targets[OVERALL]), 1 / 3)
    assert np.average(right, weights=targets["facts"]) == 1


def test_random_questions_are_new_every_time(world):
    problem, prior, _, _, codes = world
    targets, rng = capability_targets(BENCHMARK), np.random.default_rng(0)
    panel, samples = questions(problem, prior, codes, targets, 60, 12, rng)
    asked = np.concatenate([panel, *samples])
    assert len(panel) == 30 and len(asked) == len(set(asked)) == 30 + 12 * 30


def test_too_few_questions_for_a_checkpoint_are_an_error(world):
    problem, prior, _, _, codes = world
    targets, rng = capability_targets(BENCHMARK), np.random.default_rng(0)
    with pytest.raises(ValueError, match="20 questions are left"):  # it used to search for ever
        questions(problem, prior, codes, targets, 60, 2, rng, among=np.arange(20))


def rows_of(world, answers, seed=0):
    problem, prior, _, _, codes = world
    targets, rng = capability_targets(BENCHMARK), np.random.default_rng(seed)
    panel, samples = questions(problem, prior, codes, targets, 60, len(answers), rng)
    sparse = np.full(answers.shape, np.nan)
    for t, sample in enumerate(samples):
        asked = np.r_[panel, sample]
        sparse[t, asked] = answers[t, asked]
    setup = panel, samples, targets, codes
    return checkpoint_rows(problem, prior, sparse, *setup), setup


def test_only_the_asked_answers_are_used(world):
    problem, prior, _, run, _ = world
    sparse, setup = rows_of(world, run)
    pd.testing.assert_frame_equal(sparse, checkpoint_rows(problem, prior, run, *setup))


def test_attention_ignores_the_future_and_a_different_model():
    weights = run_attention([0.0, 0.0, 0.0, -0.4, -0.4], reach=4, jump=0.04)
    assert np.allclose(np.triu(weights, 1), 0) and np.allclose(np.diag(weights), 1)
    assert weights[2, 1] > weights[2, 0] > 0.5
    assert weights[4, 3] > 0.9 and weights[4, :3].max() < 0.01


def test_attend_removes_an_error_that_repeats():
    rng = np.random.default_rng(0)
    truth = np.linspace(0, 0.1, 30)
    g = pd.DataFrame({"learned": truth - 0.02, "unbiased": truth + rng.normal(0, 0.03, 30)})
    g = g.assign(sample_var=0.03**2, learned_var=0.02**2, fresh=0.1)
    change, _, _, noise = attend(g, run_attention(truth, 15, jump=1))
    assert abs(change - truth)[10:].mean() < 0.01 < abs(g.learned - truth).mean()
    assert noise[-1] < noise[0] / 9


def test_smoothing_steadies_a_trend_and_keeps_a_sudden_loss():
    rng = np.random.default_rng(0)
    truth = np.linspace(0, 0.1, 40)
    truth[25:] -= 0.05
    before, after = [], []
    for _ in range(30):
        change = truth + rng.normal(0, 0.01, 40)
        rows = {"step": range(40), "target": OVERALL, "change": change, "expected": 0.005}
        smoothed = smooth_run(pd.DataFrame(rows))
        smooth = smoothed.change.to_numpy()
        before.append(np.abs(change - truth))
        after.append(np.abs(smooth - truth))
    assert np.array_equal(smooth[:4], change[:4])  # too early to see a trend
    assert (smoothed.expected[:4] == 0.005).all() and (smoothed.expected[4:] < 0.005).all()
    before, after = np.mean(before, axis=0), np.mean(after, axis=0)
    assert after.mean() < 0.9 * before.mean()
    assert after[25:28].mean() < 1.2 * before[25:28].mean()  # right after the loss


def test_a_collapse_is_not_smoothed_away():
    """The expected error grows with the change, which must not let the old trend pull it back."""
    change = np.r_[np.linspace(0, 0.02, 8), np.full(4, -0.12)]
    rows = {
        "step": range(12),
        "target": OVERALL,
        "change": change,
        "expected": 0.01 + 0.2 * abs(change),
    }
    assert smooth_run(pd.DataFrame(rows)).change[8] < -0.11


def test_follow_run_gives_what_a_live_run_would(world):
    problem, prior, base, run, codes = world
    targets, rng = capability_targets(BENCHMARK), np.random.default_rng(0)
    past = pd.concat([rows_of(world, run, seed=s)[0] for s in range(1, 5)], ignore_index=True)
    past = past.assign(lineage=past.step % 6, true_change=past.estimate)  # never wrong before
    corrections = learn_corrections(past)
    panel, samples = questions(problem, prior, codes, targets, 60, 12, rng)
    setup = panel, samples, targets, codes
    full = follow_run(problem, prior, corrections, run, *setup)
    half = follow_run(problem, prior, corrections, run[:6], panel, samples[:6], *setup[2:])
    pd.testing.assert_frame_equal(full[full.step < 6], half)
    own = correct_rows(checkpoint_rows(problem, prior, run, *setup), corrections)
    assert np.allclose(full.expected, own.expected, atol=0)  # looking back does not shrink it
    truth = np.average(run - base, weights=targets[OVERALL], axis=1)
    overall = full[full.target == OVERALL]
    assert np.abs(overall.change.to_numpy() - truth).mean() < 0.04


def test_fit_ability_is_the_same_estimate_as_the_design_module():
    rng = np.random.default_rng(0)
    theta, alpha, beta = rng.normal(size=(50, 2)), rng.normal(size=(200, 2)), rng.normal(size=200)
    y = (rng.random(200) < 1 / (1 + np.exp(beta - alpha @ [1.5, -1]))).astype(float)
    expected = infer_theta(y[None], np.arange(200), alpha, beta, theta)[0]
    assert np.allclose(fit_ability(y, alpha, beta, theta), expected, atol=1e-4)


def test_a_base_with_few_answers_gives_unbiased_changes_and_the_rest_is_not_read():
    rng = np.random.default_rng(5)
    n, strata = 1500, np.repeat([0, 1, 2], 500)
    alpha, beta = rng.uniform(0.5, 1.5, (n, 1)), rng.normal(0, 1, n)
    context = parameter_context(rng.normal(0, 1, (200, 1)), alpha, beta)
    prior = np.zeros(6), np.full(6, 4.0)
    targets = {"overall": np.ones(n)}
    errors = []
    for _ in range(40):
        chance = expit(alpha @ [[0.2, 0.8]] - beta[:, None])
        base, child = (rng.random((n, 2)) < chance).T.astype(float)
        known, problem, panel, samples = ask_base(
            base, 100, context, strata, prior, strata, targets, 100, 2, rng
        )
        assert np.isfinite(known).sum() == 150 and np.isfinite(known[panel]).all()
        assert all(np.isfinite(known[s]).all() for s in samples)
        assert np.allclose(problem["y_parent"][np.isfinite(known)], base[np.isfinite(known)])
        rows = checkpoint_rows(problem, prior, [child], panel, samples[:1], targets, strata)
        errors.append([rows.unbiased[0] - (child - base).mean(), rows.unbiased_se[0]])
    miss, se = np.array(errors).T
    assert abs(miss.mean()) < 3 * se.mean() / np.sqrt(len(miss))
    assert miss.std() < 1.5 * se.mean()


def test_the_paired_estimate_is_the_same_when_the_base_is_known():
    rng = np.random.default_rng(6)
    y, y_base, p, strata = (
        rng.integers(0, 2, 90),
        rng.integers(0, 2, 90),
        rng.random(90),
        np.zeros(90),
    )
    known, sample = np.arange(90) < 20, np.arange(20, 50)
    args = known, sample, strata, np.ones(90)
    assert np.allclose(difference_change(y, y_base, p, *args),
                       difference_change(y, y_base, p, *args, y_base))  # fmt: skip


def test_a_stratum_with_one_answer_or_none_is_not_taken_as_exact():
    rng, strata = np.random.default_rng(1), np.repeat(np.arange(10), 100)
    y, y_base, first = (rng.random(1000) < 0.3) * 1.0, np.zeros(1000), (strata == 0) * 1.0
    nothing, found = np.zeros(1000, dtype=bool), []
    for _ in range(500):
        one_each = audit_order(strata, ~nothing, rng, 10, 0.0)
        found.append(difference_change(y, y_base, y_base, nothing, one_each, strata, first))
    change, se = np.array(found).T
    assert 0.8 < np.sqrt(np.mean(se**2)) / change.std() < 1.2
    others = audit_order(strata, strata > 0, rng, 90, 0.0)
    assert difference_change(y, y_base, y_base, nothing, others, strata, first)[1] > 0.3
