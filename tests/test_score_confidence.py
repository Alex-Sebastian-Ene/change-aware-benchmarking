"""Scores without a parent, on made-up models of three families and one of none."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

pytest.importorskip("sklearn")
pytest.importorskip("torch")
pytest.importorskip("pyarrow")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/irt"))

import score_confidence as sc  # noqa: E402
import tracker_confidence as tc  # noqa: E402
from test_tracker_confidence import N, save  # noqa: E402

from cabench import options  # noqa: E402
from cabench.design import parameter_context  # noqa: E402

BASES = {"qwen-a": 0.8, "olmo-b": -0.8, "phi-2": 0.0, "smol-d": -0.3}  # with their skill
K = 56


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """(folder of our models, folder of new ones, the families asked of the public models)."""
    ours, new = (tmp_path_factory.mktemp(name) for name in ("ours", "new"))
    rng, asked_for = np.random.default_rng(0), []
    right, hard = rng.integers(0, 10, N), rng.normal(0, 1, N)
    tempting = rng.normal(0, 1, (N, 10))  # wrong options that every model likes
    questions = pd.DataFrame({"set": "mmlu_pro", "question_id": np.arange(N), "answer": right})
    questions.to_csv(ours / "questions.csv")

    def model(skill):
        ll = tempting + rng.normal(0, 0.7, (N, 10))
        ll[np.arange(N), right] = 1.5 + skill - hard + rng.normal(0, 0.7, N)
        return np.round(ll * rng.uniform(0.7, 1.4) * 8) / 8

    for base, skill in BASES.items():
        save(ours, base, model(skill), right)
        for step in (50, 150):
            save(ours, f"{base}-run-step{step}", model(skill + 0.1), right, f"org/{base}")
    for number, skill in enumerate(np.linspace(-1, 1, 8)):
        save(new, f"mine-{number}", model(skill), right)
    theta = rng.normal(0, 1, (80, 1))
    public = (rng.random((80, N)) < expit(theta - hard)).astype(np.float32)
    items = parameter_context(theta, np.ones((N, 1)), hard)
    area = np.resize(list(tc.PRO_SUBJECTS), N)
    targets = {"overall": np.ones(N)} | {s: (area == s) * 1.0 for s in tc.PRO_SUBJECTS}
    changed = {"FINETUNE": ours, "TARGETS": targets, "QUESTIONS": 300,
               "CODES": np.unique(area, return_inverse=True)[1],
               "public_answers": lambda f: asked_for.append(list(f)) or [public]}  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        for name, value in changed.items():
            patch.setattr(tc, name, value)
        patch.setattr(sc, "ERROR", {K: (0.05, 0.1)})
        patch.setattr(sc, "CHECKED", (200,))
        patch.setattr(options, "CANDIDATES", 300)
        patch.setattr(sc.pro_data, "context", lambda *_: items)
        yield ours, new, asked_for


@pytest.fixture(scope="module")
def alone(world):
    return sc.Alone((world[0],))


def test_a_score_is_closer_than_the_asked_questions_alone(world, alone):
    models = sc.Models([world[1]])
    rows = alone.score(models).query("target == 'overall' and k == @K")
    assert len(rows) == 8 * sc.SEEDS and np.ptp(rows.true_score) > 0.3
    draws = np.array([np.random.default_rng(d).permutation(N)[:K] for d in range(500)])
    rights = [options.answered_right(ll, models.right) for ll in models.ll.values()]
    plain = [np.abs(right[draws].mean(1) - right.mean()).mean() for right in rights]
    error = (rows.score - rows.true_score).abs().mean()
    assert error < 0.8 * np.mean(plain)
    np.testing.assert_allclose(rows.score, (rows.by_answers + rows.by_options) / 2)


def test_only_the_asked_questions_are_read(world, alone):
    models = sc.Models([world[1]])
    before = alone.score(models, seeds=1)
    first = np.random.default_rng([0, 3])
    sample = sc.audit_order(tc.CODES, np.ones(N, dtype=bool), first, 200, 1.0)
    others = np.setdiff1d(np.arange(N), np.r_[alone.panel((sc.NEW,), 0)[:K], sample])
    for ll in models.ll.values():
        ll[others] = ll[others][:, ::-1]
    after = alone.score(models, seeds=1)
    pd.testing.assert_frame_equal(
        after.drop(columns="true_score"), before.drop(columns="true_score")
    )
    assert not np.allclose(after.true_score, before.true_score)


def test_nothing_is_learned_from_the_models_own_family(world, alone):
    changed = sc.Alone((world[0],))
    for name, ll in changed.past.ll.items():
        if name.startswith("qwen"):
            changed.past.ll[name] = np.roll(ll, 1, axis=1)
    models = sc.Models([world[0]])
    before, after = (a.score(models, seeds=1) for a in (alone, changed))
    mine = before.family == "qwen"
    pd.testing.assert_frame_equal(after[mine], before[mine])
    others = ~mine & (before.k == K)  # with more questions only public models are read
    assert not np.allclose(after[others].score, before[others].score)


def test_a_model_of_no_family_is_new_and_all_others_are_used(world):
    ours, new, asked_for = world
    asked_for.clear()
    a = sc.Alone((ours,))
    a.score(sc.Models([new]), seeds=1)
    a.score(sc.Models([ours]), seeds=1)
    assert asked_for == [[], ["olmo", "phi", "qwen", "smol"]]
    assert set(sc.Models([new]).about.family) == {sc.NEW}


def test_two_other_families_are_needed(world, tmp_path):
    ours = sc.Models([world[0]])
    for base in ("qwen-a", "olmo-b"):
        save(tmp_path, base, ours.ll[base], ours.right)
    with pytest.raises(ValueError, match="no two families"):
        sc.Alone((tmp_path,)).score(sc.Models([tmp_path]), seeds=1)
    with pytest.raises(ValueError, match="no scored model"):
        sc.Models([tmp_path / "qwen-a"])


def test_the_bars_allow_for_the_few_families(world, alone):
    rows = alone.score(sc.Models([world[1]]), seeds=1).query("k == @K")
    assert sc.BARS["half80"] == pytest.approx(1.638, abs=1e-3)  # and not 1.282
    whole = rows.target == "overall"
    np.testing.assert_allclose(rows.half80[whole], 0.05 * sc.BARS["half80"])
    np.testing.assert_allclose(rows.half95[~whole], 0.1 * sc.BARS["half95"])


def test_every_base_and_family_counts_the_same_in_the_usual_error():
    rows = pd.DataFrame({"k": 1, "family": list("aaab"), "base": list("xxyz"),
                         "score": [0.3, 0.3, 0.1, 0.2], "true_score": 0.0})  # fmt: skip
    found = sc.usual_error(rows)
    np.testing.assert_allclose(found, [np.sqrt((0.09 + 0.01) / 2), 0.2])


@pytest.mark.parametrize("as_good", [True, False])
def test_a_checked_score_has_no_bias_even_when_no_public_model_is_as_good(as_good):
    """Its bars hold too. It beats the asked questions alone where public models are as good."""
    rng, n = np.random.default_rng(0), 3000
    hard = rng.normal(0, 3, n)  # so different that a prediction helps
    skill = rng.normal(1.5 if as_good else -2, 0.4, (150, 1))
    bank = (rng.random((150, n)) < expit(skill - hard)).astype(np.float32)
    right = (rng.random(n) < expit(1.5 - hard)).astype(np.float32)
    assert as_good or right.mean() > bank.mean(1).max() + 0.2
    miss, plain, bars = [], [], []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tc, "CODES", np.arange(n) % 5)
        for seed in range(60):
            order = np.random.default_rng(seed)
            asked = sc.audit_order(tc.CODES, np.ones(n, dtype=bool), order, 400, 1.0)
            score, error = sc.checked(bank, right, asked, [np.ones(n)])
            miss.append(score[0] - right.mean())
            plain.append(right[asked].mean() - right.mean())
            bars.append(error[0])
    miss, bars = np.array(miss), np.array(bars)
    assert abs(miss.mean()) < 3 * miss.std() / np.sqrt(60)
    assert miss.std() < (0.95 if as_good else 1.1) * np.std(plain)
    assert 0.85 < (np.abs(miss) <= tc.BARS["half95"] * bars).mean()


def test_more_questions_give_narrower_bars_and_no_two_estimates(world, alone):
    rows = alone.score(sc.Models([world[1]]), seeds=1).query("target == 'overall'")
    checked, few = rows[rows.k == 200], rows[rows.k == K]
    assert checked[["by_answers", "by_options"]].isna().all(axis=None)
    assert few[["by_answers", "by_options"]].notna().all(axis=None)
    assert checked.half80.max() < few.half80.min()
