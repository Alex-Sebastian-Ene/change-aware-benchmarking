import numpy as np
import pandas as pd
import pytest

from cabench.paired_estimate import irt_guess, paired_rows
from cabench.question_selection import random_picked_random, static_selection
from cabench.sampling import audit_order
from cabench.track import checkpoint_rows


def true_changes(answers, y_base, targets):
    """Every target's true change since the base, from every answer

    Args:
        answers: a checkpoint's answers to every question
        y_base: the base's answers to every question
        targets: {target name: weight of every question}
    Returns:
        {target name: true change (fraction)}
    """
    truth = {}
    for target, weight in targets.items():
        truth[target] = weight @ (answers - y_base) / weight.sum()
    return truth


def test_with_every_question_asked_the_estimate_is_the_true_change(small_run):
    """Asked as chosen (counted exactly) or as random_sample (the whole subject, so nothing is
    left to correct): either way the estimate is the truth and the se is 0"""
    run, base, checkpoints, _ = small_run
    everything, nothing = np.arange(len(base)), np.array([], dtype=int)
    truth = true_changes(checkpoints[-1], base, run["targets"])
    for chosen, random_sample in ((everything, nothing), (nothing, everything)):
        rows = paired_rows(
            checkpoints[-1], base, chosen, random_sample, run["strata"], run["targets"]
        ).set_index("target")
        for target, change in truth.items():
            assert rows.estimate[target] == pytest.approx(change)
            assert rows.se[target] == pytest.approx(0)


def test_gained_minus_lost_by_hand():
    """6 questions, subjects a (0-2) and b (3-5). Question 0 is chosen; 1, 3 and 4 are random;
    2 and 5 are not asked

    flips: 0 gained, 1 lost, 3 gained, the rest the same
    a: 1/3 (question 0, exact) + 2 unasked x (1/3 x -1, the mean flip on question 1) = -1/3
    b: 3 unasked x (1/3 x mean of +1 and 0 on questions 3 and 4) = 1/2
    overall: 1/6 + 2 x (-1/6) + 3 x (1/6 x 1/2) = 1/12
    """
    y_base = np.array([0, 1, 1, 0, 1, 0], dtype=float)
    answers = np.array([1, 0, 1, 1, 1, 0], dtype=float)
    strata = np.array([0, 0, 0, 1, 1, 1])
    targets = {
        "overall": np.ones(6),
        "a": np.array([1, 1, 1, 0, 0, 0], dtype=float),
        "b": np.array([0, 0, 0, 1, 1, 1], dtype=float),
    }
    rows = paired_rows(answers, y_base, [0], [1, 3, 4], strata, targets).set_index("target")
    assert rows.estimate.to_dict() == pytest.approx({"overall": 1 / 12, "a": -1 / 3, "b": 1 / 2})
    assert rows.gained.to_dict() == {"overall": 2, "a": 1, "b": 1}
    assert rows.lost.to_dict() == {"overall": 1, "a": 1, "b": 0}
    assert rows.random_gained.to_dict() == {"overall": 1, "a": 0, "b": 1}
    assert rows.random_lost.to_dict() == {"overall": 1, "a": 1, "b": 0}
    assert rows.random_asked.to_dict() == {"overall": 3, "a": 1, "b": 2}


def test_only_the_asked_answers_are_read(small_run):
    """In the replays every checkpoint answered every question, so reading one it was not asked
    would be cheating. Checked with both guesses"""
    run, base, checkpoints, _ = small_run
    setup = run["strata"], run["targets"]
    asked = random_picked_random({**run, "rng": np.random.default_rng(0)})
    for t, (chosen, random_sample) in enumerate(asked):
        scrambled = 1 - checkpoints[t]  # every answer flipped...
        questions = np.r_[chosen, random_sample]
        scrambled[questions] = checkpoints[t][questions]  # ...except the asked ones

        rows = paired_rows(checkpoints[t], base, chosen, random_sample, *setup)
        same = paired_rows(scrambled, base, chosen, random_sample, *setup)
        pd.testing.assert_frame_equal(rows, same)

        guess = irt_guess(run, checkpoints[t], chosen)
        rows = paired_rows(checkpoints[t], base, chosen, random_sample, *setup, guess)
        guess = irt_guess(run, scrambled, chosen)
        same = paired_rows(scrambled, base, chosen, random_sample, *setup, guess)
        pd.testing.assert_frame_equal(rows, same)


@pytest.mark.parametrize("selection", [static_selection, random_picked_random])
def test_the_irt_guess_gives_the_random_check(small_run, selection):
    """guess = irt gives the tracker's random check (checkpoint_rows' unbiased, unbiased_se)"""
    run, base, checkpoints, _ = small_run
    setup = run["strata"], run["targets"]
    asked = selection({**run, "rng": np.random.default_rng(0)})
    for t, (chosen, random_sample) in enumerate(asked):
        tracker = checkpoint_rows(
            run["problem"], run["prior"], [checkpoints[t]], chosen, [random_sample],
            run["targets"], run["strata"],
        )  # fmt: skip
        guess = irt_guess(run, checkpoints[t], chosen)
        rows = paired_rows(checkpoints[t], base, chosen, random_sample, *setup, guess)
        assert list(rows.target) == list(tracker.target)
        np.testing.assert_array_equal(rows.estimate, tracker.unbiased)
        np.testing.assert_array_equal(rows.se, tracker.unbiased_se)


def test_the_random_counts_read_the_random_sample_only(small_run):
    """Flipping the chosen answers moves gained and lost, but not the random counts"""
    run, base, checkpoints, _ = small_run
    setup = run["strata"], run["targets"]
    chosen, random_sample = static_selection({**run, "rng": np.random.default_rng(0)})[-1]
    other = checkpoints[-1].copy()
    other[chosen] = 1 - other[chosen]
    rows = paired_rows(checkpoints[-1], base, chosen, random_sample, *setup)
    same = paired_rows(other, base, chosen, random_sample, *setup)
    random_columns = ["random_gained", "random_lost", "random_asked"]
    pd.testing.assert_frame_equal(rows[random_columns], same[random_columns])
    assert (rows[["gained", "lost"]] != same[["gained", "lost"]]).any().any()


@pytest.mark.parametrize("guess", ["base", "irt"])
def test_the_estimate_is_unbiased_over_random_samples(small_run, guess):
    """Chosen stays fixed and the random sample is drawn again and again: the mean estimate is 
    the true change, with either guess

    The picker keeps the rule this needs (test_the_signal_never_reads_a_random_sample_answer in
    test_subject_picker.py); that the bias is gone in numbers is checked on the replays
    """
    run, base, checkpoints, _ = small_run
    answers, strata, targets = checkpoints[-1], run["strata"], run["targets"]
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(base), 30, replace=False)
    p = None
    if guess == "irt":
        p = irt_guess(run, answers, chosen)
    rest = np.ones(len(base), dtype=bool)
    rest[chosen] = False

    estimates = []
    for _ in range(2000):
        random_sample = audit_order(strata, rest, rng, 30, power=0.0)  # 10 per subject
        rows = paired_rows(answers, base, chosen, random_sample, strata, targets, p)
        estimates.append(rows.estimate.to_numpy())
    estimates = np.array(estimates)

    truth = np.array(list(true_changes(answers, base, targets).values()))
    # 4 standard errors of the mean: a real bias would stand out, luck would not
    tolerance = 4 * estimates.std(axis=0) / np.sqrt(len(estimates)) + 1e-12
    assert (np.abs(estimates.mean(axis=0) - truth) <= tolerance).all()


def test_the_irt_guess_refuses_a_base_that_did_not_answer_everything(small_run):
    run, base, checkpoints, _ = small_run
    partial = {**run, "problem": {**run["problem"], "p_parent": np.full(len(base), 0.5)}}
    with pytest.raises(ValueError, match="answered every question"):
        irt_guess(partial, checkpoints[0], np.arange(10))
