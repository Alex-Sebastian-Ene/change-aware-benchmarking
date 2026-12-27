import numpy as np

from cabench.question_selection import SELECTIONS, random_selection, static_selection
from cabench.track import questions


def with_rng(run, seed=0):
    return {**run, "rng": np.random.default_rng(seed)}


def test_the_static_selection_is_the_trackers(small_run):
    run = small_run[0]
    panel, samples = questions(
        run["problem"], run["prior"], run["strata"], run["targets"], 60, 6,
        np.random.default_rng(0),
    )  # fmt: skip
    asked = static_selection(with_rng(run))
    assert all(np.array_equal(chosen, panel) for chosen, _ in asked)
    assert all(np.array_equal(a[1], s) for a, s in zip(asked, samples, strict=True))


def test_the_random_selection_asks_new_questions_evenly_over_subjects(small_run):
    run = small_run[0]
    asked = random_selection(with_rng(run))
    every = np.concatenate([sample for _, sample in asked])
    assert all(len(chosen) == 0 and len(sample) == 60 for chosen, sample in asked)
    assert len(set(every)) == len(every)  # new questions at every checkpoint
    for _, sample in asked:
        counts = np.bincount(run["strata"][sample], minlength=3)
        assert counts.max() - counts.min() <= 1


def test_every_picker_has_a_ground_truth_version():
    pickers = [n for n in SELECTIONS if n not in ("static", "random")]
    real = [n for n in pickers if not n.endswith("_ground_truth")]
    assert sorted(pickers) == sorted([*real, *(f"{n}_ground_truth" for n in real)])
