"""The confidence tracker on three small made-up runs in a folder like data/raw/own_evals."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logsumexp
from scipy.stats import norm

pytest.importorskip("sklearn")
pytest.importorskip("torch")
pytest.importorskip("pyarrow")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/irt"))

import tracker_confidence as tc  # noqa: E402

from cabench import options  # noqa: E402
from cabench.design import parameter_context  # noqa: E402

BASES = "qwen-a", "qwen-b", "olmo-c"
N = 420
public_answers = tc.public_answers  # the runs below get made-up ones


def save(folder, name, ll, right, base=None, repo=None):
    """A model's folder. Its questions are in another order than those of the benchmark."""
    row = base and {"base_repo": base, "base_sha": "1"}
    (folder / name).mkdir(parents=True)
    about = {"repo": repo or f"org/{name}", "revision": "1", "lineage_row": row}
    (folder / name / "model.json").write_text(json.dumps(about))
    table = pd.DataFrame({"question_id": np.arange(N).astype(str), "answer": right,
                          "pred": ll.argmax(1), "ll": list(ll.astype(np.float16))})  # fmt: skip
    table.iloc[::-1].to_parquet(folder / name / "mmlu_pro-exam.parquet")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A folder with a run of three steps from every base, and a damaged copy that is no run."""
    folder, rng = tmp_path_factory.mktemp("runs"), np.random.default_rng(0)
    right = rng.integers(0, 4, N)
    pd.DataFrame({"set": "mmlu_pro", "question_id": np.arange(N), "answer": right}).to_csv(
        folder / "questions.csv"
    )
    for base in BASES:
        ll = rng.normal(0, 1.5, (N, 10))
        ll[np.arange(N), right] += 2
        ll = np.round(ll * 8) / 8
        save(folder, base, ll, right)
        for step in (50, 150, 1000):
            child = np.round((ll + rng.normal(0, 0.4, ll.shape)) * 8) / 8
            save(folder, f"{base}-run-step{step}", child, right, f"org/{base}")
    save(folder, "qwen-a-damaged", ll, right, "org/qwen-a")
    area = np.resize(list(tc.PRO_SUBJECTS), N)
    public = [(rng.random((40, N)) < rng.random((40, 1))).astype(np.float32) for _ in range(3)]
    with pytest.MonkeyPatch.context() as patch:
        targets = {"overall": np.ones(N)} | {s: (area == s) * 1.0 for s in tc.PRO_SUBJECTS}
        new = {"FINETUNE": folder, "TARGETS": targets, "ITEM_ERROR": {28: 0.02}, "QUESTIONS": 300,
               "PANELS": 4, "CODES": np.unique(area, return_inverse=True)[1],
               "public_answers": lambda _: public}  # fmt: skip
        for name, value in new.items():
            patch.setattr(tc, name, value)
        patch.setattr(options, "CANDIDATES", 250)  # so that the panels differ
        patch.setattr(tc.pro_data, "OUT", folder)  # the item model is saved there
        yield folder


@pytest.fixture(scope="module")
def confidence(world):
    return tc.Confidence({world: 3})


def test_runs_are_read_in_the_order_of_their_steps(world):
    runs = tc.Runs(world)
    assert [(run, base) for run, base, _ in runs.runs] == [(f"{b}-run", b) for b in sorted(BASES)]
    assert runs.runs[0][2] == [f"olmo-c-run-step{s}" for s in (50, 150, 1000)]
    assert "qwen-a-damaged" not in runs.ll
    cases = runs.cases(2)
    assert len(cases) == 18 and not cases.duplicated(["run", "seed", "panel"]).any()
    panels = [runs.panel("olmo-c", number) for number in (0, 1)]
    assert all(len(set(p)) == 28 for p in panels)
    for part in (slice(0, None, 2), slice(1, None, 2)):  # the chosen ones, the random ones
        assert set(panels[0][part]) != set(panels[1][part])
    assert np.bincount(tc.CODES[panels[0][::2]]).tolist() == [1] * 14  # chosen for every subject
    with pytest.raises(ValueError, match="3 runs and not 2"):  # a new one would teach
        tc.Confidence({world: 2})


def test_wrong_log_probabilities_are_refused(world, tmp_path):
    ll = np.random.default_rng(1).normal(size=(N, 10))
    save(tmp_path, "m", ll, np.zeros(N, dtype=int))
    questions = pd.DataFrame({"question_id": np.arange(N), "answer": 0})
    file = tmp_path / "m/mmlu_pro-exam.parquet"
    np.testing.assert_allclose(tc.option_table(file, questions), ll, atol=0.01)
    with pytest.raises(ValueError, match="not the options"):
        tc.option_table(file, questions.assign(answer=1))
    pd.read_parquet(file).assign(pred=3).to_parquet(file)
    with pytest.raises(ValueError, match="not the options"):
        tc.option_table(file, questions)


def test_every_change_has_a_bar_and_only_asked_options_are_read(world, confidence):
    runs = tc.Runs(world)
    before = confidence.follow(runs, seeds=1)
    assert len(before) == 9 * 15 and (before.half80 > 0).all()
    truth = before[before.target == "overall"].set_index("checkpoint").true_change
    base, step = runs.base("olmo-c").right, runs.ll["olmo-c-run-step50"]
    known = tc.answered_right(step, runs.right).mean() - base.mean()
    assert truth["olmo-c-run-step50"] == pytest.approx(known)
    case = runs.cases(1).query("checkpoint == 'olmo-c-run-step50'").iloc[0]
    asked = runs.panel(case.base, case.panel)[: case.k]
    others = np.setdiff1d(np.arange(N), asked)
    step[others] = step[others][:, ::-1]
    after = confidence.follow(runs, seeds=1)
    pd.testing.assert_frame_equal(
        after.drop(columns="true_change"), before.drop(columns="true_change")
    )
    assert not np.allclose(after.true_change, before.true_change)


def test_the_numbers_stay_the_same(world, confidence, monkeypatch):
    """Made with the code that gave our reported numbers. The fit of an item model is not quite
    the same on every computer, so its change is set to half a point here."""
    monkeypatch.setattr(tc.ItemModel, "change", lambda *_: 0.005)
    monkeypatch.setattr(tc, "GROW", 0)  # the reported bars did not grow with the change
    rows = confidence.follow(tc.Runs(world), seeds=1).query("target == 'overall' and step == 1")
    assert rows.checkpoint.tolist() == [f"{b}-run-step150" for b in sorted(BASES)]
    known = [[-0.013604, 0.023044], [-0.006831, 0.022322], [-0.013035, 0.021716]]
    np.testing.assert_allclose(rows[["change", "half80"]], known, rtol=1e-3)


def test_the_bars_of_the_whole_benchmark_grow_with_the_change(world, confidence, monkeypatch):
    monkeypatch.setattr(tc.ItemModel, "change", lambda *_: -0.2)  # a large drop
    grown = confidence.follow(tc.Runs(world), seeds=1)
    monkeypatch.setattr(tc, "GROW", 0)
    fixed = confidence.follow(tc.Runs(world), seeds=1)
    np.testing.assert_array_equal(grown.change, fixed.change)
    whole = grown.target == "overall"
    for bar, wide in tc.BARS.items():
        more = np.hypot(fixed[bar], wide * 0.2 * fixed.change)
        np.testing.assert_allclose(grown[bar][whole], more[whole])
        np.testing.assert_array_equal(grown[bar][~whole], fixed[bar][~whole])  # subjects
    assert (grown.half80 > 1.1 * fixed.half80)[whole].all()


def test_the_bars_are_as_wide_as_they_say(world, confidence):
    rows = confidence.follow(tc.Runs(world), seeds=1)
    for bar, wide in tc.BARS.items():
        assert norm.cdf(wide) - norm.cdf(-wide) == pytest.approx(float(bar[4:]) / 100, abs=1e-4)
    np.testing.assert_allclose(rows.half95 / rows.half80, 1.96 / 1.2816)
    assert rows.verdict.tolist() == tc.verdict(rows.change, rows.half80).tolist()


def test_a_verdict_needs_the_whole_bar():
    """More than one point lower or higher, or within two points of the base."""
    cases = {(-0.03, 0.015): "dropped", (-0.03, 0.025): "unsure", (0.03, 0.015): "gained",
             (0.0, 0.015): "same", (-0.004, 0.015): "same", (0.006, 0.015): "unsure",
             (0.015, 0.012): "unsure", (0.0, 0.025): "unsure"}  # fmt: skip
    change, half = np.array(list(cases)).T
    assert tc.verdict(change, half).tolist() == list(cases.values())


def test_only_the_whole_benchmark_is_read_by_both_models(world, confidence, monkeypatch):
    runs = tc.Runs(world)
    before = confidence.follow(runs, seeds=1)
    monkeypatch.setattr(tc.ItemModel, "change", lambda *_: 1.0)  # a gain of 100 points
    after = confidence.follow(runs, seeds=1)
    whole = before.target == "overall"
    pd.testing.assert_frame_equal(after[~whole], before[~whole])
    assert (after.change > before.change + 0.05)[whole].all()
    assert (before.half95[~whole] > 1.96 * tc.UNSEEN_SUBJECT).all()


def test_the_item_model_finds_a_known_change():
    """From the 200 easiest questions, which change less than the others. It reads a bit too little,
    since it expects a checkpoint near its base."""
    rng, n = np.random.default_rng(0), 2000
    alpha, beta = rng.normal(0.8, 0.3, (n, 3)), rng.normal(0, 1, n)

    def answers(ability):  # chances, so that no luck is in them
        return expit(ability @ alpha.T - beta)

    start = rng.normal(0, 0.7, (60, 3))
    parents, children = answers(start), answers(start + rng.normal(0, 0.3, (60, 3)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tc.pro_data, "context", lambda *_: parameter_context(start, alpha, beta))
        model = tc.ItemModel(parents, parents, children, "made-up")
    base, now = answers(np.zeros((1, 3)))[0], answers(np.full((1, 3), 0.4))[0]
    true, asked = (now - base).mean(), np.argsort(beta)[:200]
    plain = (now - base)[asked].mean()
    found = model.change(base, now[asked], asked)
    assert abs(found - true) < 0.5 * abs(plain - true)
    assert model.change(base, now, np.arange(n)) == pytest.approx(true)


@pytest.fixture(scope="module")
def two_expectations():
    """An item model whose past fine-tunes all moved a little, while its public models differ a
    lot, and the chance of a right answer to every question at an ability."""
    rng, n = np.random.default_rng(1), 2000
    alpha, beta = rng.normal(0.8, 0.3, (n, 3)), rng.normal(0, 1, n)

    def chance(ability):
        return expit(ability @ alpha.T - beta)

    public = rng.normal(0, 0.7, (60, 3))
    parents, children = chance(public), chance(public + rng.normal(0, 0.05, (60, 3)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tc.pro_data, "context", lambda *_: parameter_context(public, alpha, beta))
        yield tc.ItemModel(parents, parents, children, "made-up"), chance


def test_the_answers_choose_the_expectation(two_expectations, monkeypatch):
    """A large change is read nearly as well as when only large ones are expected, and no change
    nearly as well as when only small ones are."""
    model, chance = two_expectations
    rng, base = np.random.default_rng(2), chance(np.zeros((1, 3)))[0]
    miss = {}
    for size in (0, -0.6):
        now, cases = chance(np.full((1, 3), size))[0], []
        for _ in range(40):
            asked = rng.permutation(len(base))[:100]
            before, after = ((rng.random(len(base)) < c).astype(float) for c in (base, now))
            cases.append((before, after[asked], asked, (after - before).mean()))
        for large in (0, tc.LARGE, 1):
            monkeypatch.setattr(tc, "LARGE", large)
            miss[size, large] = np.mean([abs(model.change(*c) - true) for *c, true in cases])
        monkeypatch.undo()
    only_small, both, only_large = (miss[-0.6, large] for large in (0, tc.LARGE, 1))
    assert both - only_large < 0.2 * (only_small - only_large)
    only_small, both, only_large = (miss[0, large] for large in (0, tc.LARGE, 1))
    assert both - only_small < 0.5 * (only_large - only_small)


def test_without_a_chance_of_a_large_change_only_past_fine_tunes_count(
    two_expectations, monkeypatch
):
    model, chance = two_expectations
    base, now, asked = *chance(np.array([[0.0] * 3, [-0.3] * 3])).round(), np.arange(0, 2000, 20)
    start = model.ability(base[None])[0]
    ability = model.read(now[asked], asked, start, model.near)[0]
    moved = np.subtract(*model.context["predict"](np.vstack([ability, start])))
    moved[asked] = (now - base)[asked]
    monkeypatch.setattr(tc, "LARGE", 0)
    assert model.change(base, now[asked], asked) == pytest.approx(moved.mean())


def test_how_well_an_expectation_fits_is_over_all_abilities(two_expectations):
    """Checked by drawing abilities from the expectation."""
    model, chance = two_expectations
    rng, start, asked = np.random.default_rng(3), np.full(3, 0.2), np.arange(40)
    answers = (rng.random(40) < chance(start[None] - 0.5)[0][asked]).astype(float)
    for precision in (model.near, model.far):
        drawn = rng.multivariate_normal(start, np.linalg.inv(precision), 200_000)
        z = drawn @ model.context["alpha"][asked].T - model.context["beta"][asked]
        known = logsumexp((answers * z - np.logaddexp(0, z)).sum(1)) - np.log(len(z))
        assert model.read(answers, asked, start, precision)[1] == pytest.approx(known, abs=0.05)


def test_large_changes_are_learned_from_pairs_far_apart(two_expectations):
    model, chance = two_expectations
    public = model.context["theta"]
    score, ability = chance(public).mean(1), model.ability(chance(public))
    gaps = {(i, j): abs(score[i] - score[j]) for i in range(60) for j in range(i)}
    far = [ability[i] - ability[j] for (i, j), gap in gaps.items() if 0.05 <= gap <= 0.4]
    assert min(gaps.values()) < 0.05 and max(gaps.values()) > 0.4  # so both limits matter
    known = np.transpose(far) @ far / len(far)
    np.testing.assert_allclose(np.linalg.inv(model.far), known, rtol=0.01, atol=0.01)


def test_the_two_changes_are_averaged(two_expectations, monkeypatch):
    """By how likely each expectation is once the answers are read."""
    model, chance = two_expectations
    base, now, asked = *chance(np.array([[0.0] * 3, [-0.2] * 3])).round(), np.arange(0, 2000, 20)
    start, found = model.ability(base[None])[0], []
    near, far = (model.read(now[asked], asked, start, p)[1] for p in (model.near, model.far))
    odds = 0.4 / 0.6 * np.exp(far - near)
    assert 0.1 < odds / (1 + odds) < 0.9  # so both count
    for large in (0, 1, 0.4):
        monkeypatch.setattr(tc, "LARGE", large)
        found.append(model.change(base, now[asked], asked))
    assert abs(found[1] - found[0]) > 0.01
    assert found[2] == pytest.approx((found[0] + odds * found[1]) / (1 + odds))


def test_public_models_must_differ(monkeypatch):
    monkeypatch.setattr(
        tc.pro_data, "context", lambda *_: parameter_context(np.eye(3), np.ones((8, 3)), np.ones(8))
    )
    alike = np.tile([0.0, 1.0], (3, 4))
    with pytest.raises(ValueError, match="far enough apart"):
        tc.ItemModel(alike, alike, alike, "alike")


def test_a_base_is_known_by_its_name_on_hugging_face(world, confidence, tmp_path, monkeypatch):
    """Not by its folder's name or by who uploaded it."""
    runs, families, without, repo = tc.Runs(world), [], [], "mirror/Qwen-B"
    save(tmp_path, "start", runs.ll["qwen-b"], runs.right, repo=repo)
    for name in ("x-step1", "x-step2", "single-step1"):
        save(tmp_path, name, runs.ll["qwen-b-run-step50"], runs.right, repo)
    prior, public = confidence.prior, runs.public
    monkeypatch.setattr(tc, "public_answers", lambda f: families.append(f) or public)
    monkeypatch.setattr(confidence, "prior", lambda b, a: without.append(b) or prior(b, a))
    rows = confidence.follow(tc.Runs(tmp_path), seeds=1)
    assert set(rows.run) == {"x"} and families == [["qwen"]] and without == ["qwen-b"]
    with pytest.raises(ValueError, match="no run"):
        tc.Runs(tmp_path / "x-step1")


def test_nothing_is_learned_from_runs_of_the_same_base(world, confidence):
    runs, changed, mine = tc.Runs(world), tc.Confidence({world: 3}), "qwen-b"
    ll = changed.past[0][0].ll
    for name in ll:
        if name.startswith(mine):
            ll[name] = np.roll(ll[name], 1, axis=1)
    before, after = (c.follow(runs, seeds=1) for c in (confidence, changed))
    pd.testing.assert_frame_equal(after.query("base == @mine"), before.query("base == @mine"))
    assert not np.allclose(
        after.query("base != @mine").change, before.query("base != @mine").change
    )


def test_public_relatives_of_a_base_are_not_used(tmp_path, monkeypatch):
    """They are found by their name, their base's or their architecture, and take their lineage
    with them."""
    rows = [
        ("a/Qwen2.5-7B", None, "Qwen2ForCausalLM"),
        ("a/hidden", None, "Qwen2ForCausalLM"),
        ("a/lite", "HuggingFaceTB/SmolLM2-1.7B", "LlamaForCausalLM"),
        ("a/dolphin-2.9-llama3", "a/Llama-3", "LlamaForCausalLM"),
        ("a/phi-4", None, "LlamaForCausalLM"),
        ("a/old", None, "PhiForCausalLM"),
        ("a/OLMo-2-7B", None, "Olmo2ForCausalLM"),
        ("a/companion", None, "LlamaForCausalLM"),
    ]
    info = pd.DataFrame(rows, columns=["fullname", "Base Model", "Architecture"])
    info.to_parquet(tmp_path / "contents.parquet")
    names = np.r_[info.fullname.str.replace("/", "__"), ["b__not-in-the-metadata"]]
    lineage, Y = np.array([0, 1, 2, 3, 4, 5, 6, 1, 7]), np.arange(9)[:, None]
    monkeypatch.setattr(tc, "RAW", tmp_path)
    pairs = pd.DataFrame({"parent": names[[0, 3, 4]], "child": names[[7, 8, 5]]})
    pairs["lineage"] = pairs.child.map(dict(zip(names, lineage, strict=True)))
    monkeypatch.setattr(tc.pro_data, "leaderboard", lambda: (Y, names, lineage, pairs))
    left = {f: [y.ravel().tolist() for y in public_answers(f)]
            for f in (("qwen",), ("olmo", "phi", "smol"))}  # fmt: skip
    assert left[("qwen",)] == [[2, 3, 4, 5, 6, 8], [3, 4], [8, 5]]
    assert left["olmo", "phi", "smol"] == [[0, 1, 3, 7, 8], [0, 3], [7, 8]]
    assert len(public_answers(())[0]) == 9  # without a family nobody is a relative


def test_every_base_has_a_family():
    bases = "qwen2.5-72b", "smollm2-1.7b", "olmo-2-0425-1b", "phi-2", "falcon3-10b-base"
    assert [tc.family_of(b) for b in bases] == ["qwen", "smol", "olmo", "phi", "falcon"]
    with pytest.raises(ValueError, match="no family"):
        tc.family_of("llama-3-8b")
