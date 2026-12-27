import numpy as np
import pytest

from cabench import subject_picker
from cabench.question_selection import static_selection
from cabench.subject_picker import (
    estimate_subjects,
    first_parts,
    pick_random,
    pick_vopt,
    picker_design,
    share_out,
    size_memory_signal,
    split_for_signal,
    subject_names,
    subject_quotas,
)

PICKERS = [
    (first, second, signal)
    for first, second in [("random", "random"), ("random", "vopt"), ("panel", "random")]
    for signal in ["size_memory", "ground_truth"]
]  # every picker selection in cabench.question_selection


def with_rng(run, seed=0):
    return {**run, "rng": np.random.default_rng(seed)}


def without_ground_truth(run):
    """The run as a real picker gets it: a KeyError if it ever reads the true changes."""
    return {name: value for name, value in run.items() if name != "ground_truth"}


def test_questions_are_shared_in_proportion_and_a_full_subject_passes_its_share_on():
    weights = np.r_[20, 3, np.full(12, 0.5)]  # health +20, biology +3, the rest +0.5 points
    counts = share_out(weights, 100, np.full(14, 40))
    assert counts.sum() == 100 and counts[0] == 40  # health is capped
    assert counts[1] > 4 * counts[2:].max()  # biology gets about 6 times a small subject
    assert np.ptp(share_out(np.zeros(4), 10, np.full(4, 40))) <= 1  # no change: spread evenly


def test_a_subject_gets_no_more_than_it_has_left():
    strata = np.repeat([0, 1], [50, 50])
    available = np.r_[np.zeros(45, dtype=bool), np.ones(55, dtype=bool)]  # 5 maths left
    quotas = subject_quotas(np.array([1.0, 0.0]), 30, available, strata)
    assert list(quotas) == [5, 25]


def test_the_signal_is_the_larger_of_now_and_the_last_checkpoint():
    now, before = np.array([0.01, -0.2, 0.0]), np.array([-0.1, 0.05, 0.0])
    assert np.allclose(size_memory_signal(now, None), [0.01, 0.2, 0.0])
    assert np.allclose(size_memory_signal(now, before), [0.1, 0.2, 0.0])


def test_subjects_are_found_by_their_targets(small_run):
    assert subject_names(small_run[0]) == ["maths", "code", "facts"]


def test_subjects_are_estimated_from_the_asked_answers_only(small_run):
    run, _, checkpoints, _ = small_run
    seen = []

    def ask(t, questions):
        """Checkpoint t's answers, noting which questions were asked."""
        seen.append(questions)
        return checkpoints[t][questions]

    chosen, random_sample = static_selection(with_rng(run))[2]
    change = estimate_subjects({**run, "ask": ask}, 2, chosen, random_sample)
    assert len(seen) == 1 and set(seen[0]) == set(chosen) | set(random_sample)
    assert change.shape == (3,) and np.all(np.abs(change) < 0.5)


@pytest.mark.parametrize(("first_part", "second_part", "signal"), PICKERS)
def test_every_picker_asks_k_questions_and_starts_with_statics(
    small_run, first_part, second_part, signal
):
    run = small_run[0]
    if signal == "size_memory":
        run = without_ground_truth(run)  # a real picker never sees the truth
    asked = picker_design(with_rng(run), first_part, second_part, signal)
    static = static_selection(with_rng(run))
    n_first = 2 * 3 if first_part == "panel" else 30  # static's random questions in the first part
    split = (first_part, second_part, signal) == ("random", "random", "size_memory")
    for (chosen, sample), (panel, static_sample) in zip(asked, static, strict=True):
        everything = np.r_[chosen, sample]
        assert len(everything) == run["k"] == len(set(everything))  # k questions, none twice
        first = static_sample[:n_first]
        assert set(first) <= set(everything)  # static's random start is asked
        if first_part == "panel":
            assert np.array_equal(chosen[: len(panel)], panel)  # static's panel
        still_random = np.intersect1d(sample, first)  # half B if split, else all of it
        assert len(still_random) == (n_first // 2 if split else n_first)
        counts = np.bincount(run["strata"][still_random], minlength=3)
        assert np.ptp(counts) <= 1  # every subject keeps its share of random questions
        if split:  # half A, which the signal reads, is even too: the signal sees every subject
            assert np.ptp(np.bincount(run["strata"][chosen], minlength=3)) <= 1


def test_the_split_moves_half_the_even_sample_to_chosen_and_leaves_the_panel():
    sample = np.arange(10, 20)
    chosen, random_sample = split_for_signal("random", np.array([], dtype=int), sample)
    assert list(chosen) == list(range(10, 15)) and list(random_sample) == list(range(15, 20))
    panel, floor = np.array([1, 2]), np.array([3, 4])
    chosen, random_sample = split_for_signal("panel", panel, floor)
    assert list(chosen) == [1, 2] and list(random_sample) == [3, 4]


@pytest.mark.parametrize("first_part", ["random", "panel"])
def test_the_signal_never_reads_a_random_sample_answer(small_run, first_part):
    """The random check is unbiased only if no answer in random_sample decided the quotas."""
    run, _, checkpoints, _ = small_run
    reads = []

    def ask(t, questions):
        """Checkpoint t's answers, noting which questions were read."""
        reads.append(set(questions))
        return checkpoints[t][questions]

    run = {**without_ground_truth(run), "ask": ask}
    asked = picker_design(with_rng(run), first_part, "random", "size_memory")
    signal_reads = reads[0::2]  # every checkpoint reads twice: the signal, then all k
    for read, (chosen, sample) in zip(signal_reads, asked, strict=True):
        assert read <= set(chosen) and not read & set(sample)


@pytest.mark.parametrize(("first_part", "second_part"), [p[:2] for p in PICKERS[1::2]])
def test_with_the_ground_truth_the_subject_that_moved_most_gets_the_most(
    small_run, first_part, second_part
):
    run = small_run[0]
    for chosen, sample in picker_design(with_rng(run), first_part, second_part, "ground_truth"):
        picked = chosen if second_part == "vopt" else sample[30 if first_part == "random" else 6 :]
        counts = np.bincount(run["strata"][picked], minlength=3)
        assert counts[0] > counts[1] > counts[2]  # maths moved most, facts not at all


def test_the_first_part_is_statics_questions(small_run):
    run = small_run[0]
    static = static_selection(with_rng(run))
    randoms = first_parts(with_rng(run), "random")
    panels = first_parts(with_rng(run), "panel")
    for (panel, sample), (nothing, even), (same_panel, floor) in zip(
        static, randoms, panels, strict=True
    ):
        assert len(nothing) == 0 and np.array_equal(even, sample)  # static's even random sample
        assert np.array_equal(same_panel, panel)  # static's panel
        assert np.array_equal(floor, sample[:6])  # the start of static's even random sample
        assert list(np.bincount(run["strata"][floor], minlength=3)) == [2, 2, 2]  # 2 per subject


def test_a_wrong_setting_fails_loudly(small_run):
    run = with_rng(small_run[0])
    with pytest.raises(ValueError):
        first_parts(run, "vopt")
    with pytest.raises(ValueError):
        picker_design(run, "random", "panel", "size_memory")
    with pytest.raises(ValueError):
        picker_design(run, "random", "random", "size")
    targets = dict(run["targets"])
    del targets["facts"]  # no target weighs exactly the facts questions
    with pytest.raises(ValueError):
        subject_names({**run, "targets": targets})


def test_random_picks_fill_every_quota_with_questions_not_asked_yet():
    strata = np.repeat([0, 1, 2], [20, 20, 20])
    available = np.ones(60, dtype=bool)
    available[[0, 1, 2, 20, 40]] = False  # asked already
    quotas = np.array([5, 0, 3])
    drawn = pick_random(strata, quotas, available, np.random.default_rng(0))
    assert len(drawn) == len(set(drawn)) == 8  # no repeats
    assert available[drawn].all()  # only questions not asked yet
    assert list(np.bincount(strata[drawn], minlength=3)) == [5, 0, 3]  # exactly the quotas
    again = pick_random(strata, quotas, available, np.random.default_rng(0))
    assert np.array_equal(drawn, again)  # the same seed draws the same questions


def test_vopt_picks_fill_every_quota_with_questions_not_asked_yet(small_run):
    run = small_run[0]
    available = np.ones(len(run["strata"]), dtype=bool)
    available[:100] = False  # maths questions -99 asked already
    picked = pick_vopt(run, np.array([4, 0, 2]), available)
    assert len(picked) == len(set(picked)) == 6  # no repeats
    assert available[picked].all()  # only questions not asked yet
    assert list(np.bincount(run["strata"][picked], minlength=3)) == [4, 0, 2]  # exactly the quotas


def test_every_checkpoint_remembers_the_last_ones_estimate_on_all_k(small_run, monkeypatch):
    run = without_ground_truth(small_run[0])
    estimates, remembered = [], []
    real_estimate, real_signal = subject_picker.estimate_subjects, subject_picker.size_memory_signal

    def estimate(*args):
        """estimate_subjects, noting every estimate it makes."""
        change = real_estimate(*args)
        estimates.append(change)
        return change

    def signal(now, before):
        """size_memory_signal, noting what the signal remembers."""
        remembered.append(before)
        return real_signal(now, before)

    monkeypatch.setattr(subject_picker, "estimate_subjects", estimate)
    monkeypatch.setattr(subject_picker, "size_memory_signal", signal)
    picker_design(with_rng(run), "random", "random", "size_memory")
    assert remembered[0] is None  # nothing to remember at the first checkpoint
    for t in range(1, len(remembered)):
        assert np.array_equal(remembered[t], estimates[2 * t - 1])


@pytest.mark.parametrize("first_part", ["random", "panel"])
def test_with_the_real_signal_the_subject_that_moved_gets_the_most(small_run, first_part):
    run, base = small_run[0], small_run[1]
    moved = base.copy()
    moved[run["strata"] == 0] = 1.0  # every maths question now right: only maths moves

    def ask(t, questions):
        """Every checkpoint's answers: the base's, with every maths question right."""
        return moved[questions]

    run = {**without_ground_truth(run), "ask": ask}
    n_before_picked = 15 if first_part == "random" else 6  # half B, or the floor
    for _, sample in picker_design(with_rng(run), first_part, "random", "size_memory"):
        counts = np.bincount(run["strata"][sample[n_before_picked:]], minlength=3)
        assert counts[0] > counts[1] and counts[0] > counts[2]  # maths gets the most


def test_no_subject_gets_more_than_max_picked(small_run, monkeypatch):
    monkeypatch.setattr(subject_picker, "MAX_PICKED", 12)
    run = small_run[0]
    for _, sample in picker_design(with_rng(run), "random", "random", "ground_truth"):
        counts = np.bincount(run["strata"][sample[30:]], minlength=3)  # the picked questions
        assert counts.max() <= 12 and counts.sum() == 30  # capped, and the rest passed on
