import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from cabench.ablation import Layout, n_units  # noqa: E402
from cabench.evaluation import COLUMNS, QuestionSet, evaluate_exam  # noqa: E402
from cabench.testbed import (  # noqa: E402
    BatchedScorer,
    Editor,
    Ladder,
    noise_names,
    plan_ladders,
    unit_order,
    variants,
)


class CharTokenizer:
    """One token per character."""

    eos_token_id, pad_token_id, bos_token_id = 1, 0, None

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=[ord(c) % 50 + 3 for c in text])


def tiny_model(layers=3):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=layers, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=512)
    return transformers.Qwen2ForCausalLM(cfg).float().eval()


def layout_of(model):
    return Layout.from_config(model.config.to_dict())


def state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_ladders_check_their_inputs():
    with pytest.raises(ValueError):
        Ladder("b", "random_neuron", (0.02, 0.01), seed=1)  # not increasing
    with pytest.raises(ValueError):
        Ladder("b", "targeted_neuron", (0.01,))  # no target
    with pytest.raises(ValueError):
        Ladder("b", "random_head", (0.1,))  # no seed
    lad = Ladder("b", "targeted_neuron", (0.01, 0.02), target="computer science", layers="first")
    assert lad.unit == "neuron" and lad.name == "b-targeted_neuron-computer_science-first"
    with pytest.raises(ValueError):
        Ladder("b", "noise", (0.1,), seed=1, layers="early")  # noise goes into every layer
    with pytest.raises(ValueError):
        Ladder("b", "targeted_neuron", (0.01,), target="maths")  # not an MMLU-Pro subject
    with pytest.raises(ValueError):
        Ladder("b", "noise", (0.1,), seed=1.5)
    # A seed read back from a CSV (400.0, or NaN for none) gives the same ladder as the integer.
    read = Ladder("b", "noise", (0.1,), seed=400.0)
    assert read == Ladder("b", "noise", (0.1,), seed=400) and read.name == "b-noise-s400"
    assert type(read.seed) is int
    assert Ladder("b", "targeted_neuron", (0.01,), target="law", seed=float("nan")).seed is None


def test_plans_take_one_subject_as_a_target():
    one = {"families": [{"base": "b", "kind": "targeted_neuron", "doses": [0.1],
                         "targets": "math", "select": "activity"}]}
    assert [lad.name for lad in plan_ladders(one)] == ["b-targeted_neuron-math-activity"]
    every = {"families": [{**one["families"][0], "targets": "all"}]}
    assert len(plan_ladders(every)) == 14


def test_variants_chain_their_stages_with_stable_ids():
    lads = [Ladder("b", "random_head", (0.1, 0.2, 0.3), seed=7), Ladder("b", "noise", (0.05,),
                                                                     seed=7)]
    v = variants(lads, {"b": "abc"})
    assert list(v.stage) == [1, 2, 3, 1]
    assert pd.isna(v.parent_id.iloc[0]) and v.parent_id.iloc[1] == v.variant_id.iloc[0]
    assert v.variant_id.nunique() == 4
    assert list(variants(lads, {"b": "abc"}).variant_id) == list(v.variant_id)
    assert set(variants(lads, {"b": "abd"}).variant_id).isdisjoint(v.variant_id)


def test_variant_records_keep_whole_number_seeds():
    lads = [Ladder("b", "noise", (0.05,), seed=7),
            Ladder("b", "targeted_neuron", (0.1,), target="law", select="activity")]
    v = variants(lads, {"b": "abc"})
    assert str(v.seed.dtype) == "Int64"
    records = [{k: (None if pd.isna(x) else x) for k, x in r.items()}
               for r in v.to_dict("records")]
    assert [json.dumps(r["seed"]) for r in records] == ["7", "null"]  # not 7.0
    read_back = pd.read_csv(io.StringIO(v.to_csv(index=False)))  # seeds 7.0 and NaN
    rebuilt = Ladder("b", "noise", (0.05,), seed=read_back.seed[0])
    assert variants([rebuilt], {"b": "abc"}).variant_id[0] == v.variant_id[0]


def test_unit_orders_are_nested_within_their_layers():
    layout = Layout(layers=6, heads=4, head_dim=8, neurons=10)
    early = unit_order(Ladder("b", "band_neuron", (0.05, 0.1), seed=3, layers="early"), layout)
    assert len(early) == n_units(0.1, 60) and set(early // 10) <= {0, 1}
    rand = unit_order(Ladder("b", "random_neuron", (0.1,), seed=3), layout)
    heads = unit_order(Ladder("b", "random_head", (0.5,), seed=3), layout)
    assert len(heads) == 12
    # Each random kind draws its own stream: a band over every layer, with the same seed and
    # the same units to draw from, is still another order than random_neuron's.
    band_all = unit_order(Ladder("b", "band_neuron", (0.1,), seed=3), layout)
    assert len(band_all) == len(rand) and not np.array_equal(rand, band_all)
    scores = pd.DataFrame([{"unit": "neuron", "unit_id": u, "category": c,
                            "attribution": (u if c == "health" else 0.0)}
                           for u in range(60) for c in ("health", "law")])
    top = unit_order(Ladder("b", "targeted_neuron", (0.05,), target="health"), layout, scores)
    assert list(top) == [59, 58, 57]
    second = unit_order(Ladder("b", "targeted_neuron", (0.05,), target="health",
                               layers="first"), layout, scores)
    assert list(second) == [29, 28, 27]
    with pytest.raises(ValueError):
        unit_order(Ladder("b", "band_neuron", (0.5,), seed=1, layers="late"), layout)


def test_targeting_prefers_units_that_matter_for_the_target_only():
    layout = Layout(layers=2, heads=2, head_dim=4, neurons=500)  # 1,000 neurons: 1 is generic
    attribution = {(u, c): 0.0 for u in range(1000) for c in ("health", "law", "math")}
    attribution.update({(7, "health"): 4.0, (7, "law"): 3.0, (7, "math"): 3.0})  # generic
    attribution.update({(8, "health"): 1.2, (8, "law"): 0.9})  # more for health, but law too
    attribution.update({(9, "health"): 0.6, (10, "health"): 0.5, (10, "math"): 0.1})
    scores = pd.DataFrame([{"unit": "neuron", "unit_id": u, "category": c, "attribution": a}
                           for (u, c), a in attribution.items()])
    lad = Ladder("b", "targeted_neuron", (0.003,), target="health")
    assert lad.select == "margin" and lad.name == "b-targeted_neuron-health"
    assert list(unit_order(lad, layout, scores)) == [9, 10, 8]  # 7 is left out
    old = Ladder("b", "targeted_neuron", (0.003,), target="health", select="contrast")
    assert old.name.endswith("-contrast") and list(unit_order(old, layout, scores))[0] == 7
    assert variants([lad], {"b": "x"}).variant_id[0] != variants([old], {"b": "x"}).variant_id[0]
    with pytest.raises(ValueError):
        Ladder("b", "noise", (0.1,), seed=1, select="margin")


@pytest.mark.parametrize("kind", ["random_neuron", "random_head"])
def test_editor_builds_each_stage_and_restores_exactly(kind):
    model = tiny_model()
    layout = layout_of(model)
    lad = Ladder("b", kind, (0.1, 0.25, 0.5), seed=1)
    order = unit_order(lad, layout)
    before = state(model)
    ed = Editor(model, layout, lad, order)
    width = layout.head_dim if kind == "random_head" else 1
    weight = "o_proj" if kind == "random_head" else "down_proj"
    for dose in (0.25, 0.1, 0.5):  # any order
        ed.stage(dose)
        zero_cols = sum(int((p.abs().sum(0) == 0).sum()) for n, p in model.named_parameters()
                        if weight in n)
        assert zero_cols == n_units(dose, layout.total(lad.unit)) * width
    ed.restore()
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_noise_is_reproducible_scaled_and_restored():
    model = tiny_model()
    layout = layout_of(model)
    before = state(model)
    lad = Ladder("b", "noise", (0.05, 0.2), seed=11)
    ed = Editor(model, layout, lad)
    names = noise_names(model)
    assert len(names) == 7 * 3
    ed.stage(0.2)
    first = {n: model.get_parameter(n).detach().clone() for n in names}
    ed.stage(0.05)
    ed.stage(0.2)
    for n in names:
        assert torch.equal(first[n], model.get_parameter(n))
        rel = ((first[n] - before[n]) / before[n].std()).std()
        assert abs(float(rel) - 0.2) < 0.05
    ed.close()  # an editor saves the weights it finds, so build the next one after this
    assert ed.saved == []
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    other = Editor(model, layout, Ladder("b", "noise", (0.2,), seed=12))
    other.stage(0.2)
    assert not torch.equal(first[names[0]], model.get_parameter(names[0]))
    other.close()
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def question_set(n=7):
    rows = pd.DataFrame({
        "question_id": [str(i) for i in range(n)],
        "subject": ["x"] * n, "topic": "",
        "question": [f"Which is item {i}{'?' * (i % 3)}" for i in range(n)],
        "options": [("a", "b", "c", "d")] * n,
        "answer": [i % 4 for i in range(n)],
        "context": "",
    })[COLUMNS]

    def prompt(r):  # two groups: the last two questions have other worked examples
        shots = "Shared worked examples, the same for most." if int(r["question_id"]) < 5 \
            else "Different examples for the rest of them."
        return f"{shots}\n\n{r['question']}\nAnswer:"

    return QuestionSet("t", rows, prompt, lambda r: ["A", "B", "C", "D"])


def test_batched_scorer_matches_one_question_at_a_time():
    model, tok = tiny_model(), CharTokenizer()
    qs = question_set()
    scorer = BatchedScorer(tok, qs.rows, qs.exam_prompt, qs.exam_choices, batch_size=3)
    assert scorer.summary()["groups"] == 2
    got = scorer.score(model, "cpu")
    want, _ = evaluate_exam(model, tok, qs, qs.rows, "cpu")
    assert list(got.question_id) == list(want.question_id)
    for a, b in zip(got.ll, want.ll, strict=True):
        assert np.allclose(a, b, atol=1e-4)
    assert (got.pred == want.pred).all() and (got.correct == want.correct).all()
    capped = BatchedScorer(tok, qs.rows, qs.exam_prompt, qs.exam_choices, batch_size=3,
                           max_cache_tokens=120)
    assert all(len(b.rows) * (len(g.prefix) + max(map(len, b.suffixes))) <= 120
               for g in capped.groups for b in g.batches if len(b.rows) > 1)
    assert capped.summary()["batches"] > scorer.summary()["batches"]
    again = capped.score(model, "cpu")
    assert (again.pred == got.pred).all()
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(again.ll, got.ll, strict=True))


@pytest.mark.parametrize("ladder", [Ladder("b", "noise", (0.1, 0.3), seed=5),
                                    Ladder("b", "random_head", (0.25, 0.5), seed=5)])
def test_written_weights_equal_the_scored_ones(ladder):
    from cabench.testbed import apply_to_tensors

    model = tiny_model()
    layout = layout_of(model)
    order = unit_order(ladder, layout) if ladder.unit else None
    tensors = {k: v.detach().clone() for k, v in model.state_dict().items()}
    apply_to_tensors(tensors, layout, ladder, order, 0.3 if ladder.unit is None else 0.5)
    ed = Editor(model, layout, ladder, order)
    ed.stage(0.3 if ladder.unit is None else 0.5)
    assert all(torch.equal(tensors[k], v) for k, v in model.state_dict().items())
    ed.restore()


def test_neuron_activity_measures_each_subjects_own_tokens():
    from cabench.ablation_scoring import Question, neuron_activity, shared_prefix

    model = tiny_model(layers=2)
    layout = layout_of(model)
    shots = [5, 6, 7, 8, 9]
    qs = [Question(i, cat, tuple(shots + own), (10, 11), 0)
          for i, (cat, own) in enumerate([("health", [20, 21, 22]), ("health", [23, 24]),
                                          ("law", [30, 31, 32, 33])])]
    assert shared_prefix(qs) == 5
    got = neuron_activity(model, qs, layout, "cpu", shared=5)
    assert set(got.category) == {"health", "law"} and len(got) == 2 * layout.total("neuron")
    seen = {}
    down = model.model.layers[1].mlp.down_proj
    h = down.register_forward_pre_hook(lambda m, args: seen.setdefault("a", args[0]))
    with torch.no_grad():
        model.model(input_ids=torch.tensor([qs[2].input_ids]))
    h.remove()
    want = (seen["a"][0, 5:].abs().mean(0) * down.weight.norm(dim=0)).detach()
    law = got[(got.category == "law") & (got.layer == 1)].sort_values("index").activity
    assert np.allclose(law.to_numpy(), want.numpy(), rtol=1e-5)


def test_activity_rules_rank_by_activity_on_the_target():
    layout = Layout(layers=1, heads=2, head_dim=4, neurons=6)
    act = {"health": [5.0, 1.0, 3.0, 0.0, 2.0, 0.0], "law": [5.0, 0.0, 2.5, 0.0, 0.0, 0.0],
           "math": [0.0, 0.0, 0.5, 0.0, 0.0, 0.0]}
    activity = pd.DataFrame([{"unit": "neuron", "unit_id": u, "category": c, "activity": v[u]}
                             for c, v in act.items() for u in range(6)])
    mean = Ladder("b", "targeted_neuron", (0.5,), target="health", select="activity")
    assert list(unit_order(mean, layout, activity=activity)) == [0, 4, 2]  # 2.5, 2.0, 1.5
    peak = Ladder("b", "targeted_neuron", (0.5,), target="health", select="activity-margin")
    assert list(unit_order(peak, layout, activity=activity)) == [4, 1, 2]  # 2.0, 1.0, 0.5
    with pytest.raises(ValueError):
        unit_order(mean, layout)  # no activity given


def test_rankings_must_come_from_the_same_model():
    layout = Layout(layers=2, heads=2, head_dim=4, neurons=6)  # 12 neurons

    def activity(lay):
        ids = np.arange(lay.total("neuron"))
        layer, index = lay.locate("neuron", ids)
        return pd.DataFrame([{"unit": "neuron", "unit_id": u, "layer": la, "index": i,
                              "category": c, "activity": float(u if c == "health" else 0)}
                             for u, la, i in zip(ids, layer, index, strict=True)
                             for c in ("health", "law")])

    lad = Ladder("b", "targeted_neuron", (0.25,), target="health", select="activity")
    assert list(unit_order(lad, layout, activity=activity(layout))) == [11, 10, 9]
    smaller = Layout(layers=2, heads=2, head_dim=4, neurons=3)  # ids 0-5 are valid here too
    with pytest.raises(ValueError, match="this model's"):
        unit_order(lad, layout, activity=activity(smaller))
    regrouped = Layout(layers=4, heads=2, head_dim=4, neurons=3)  # 12 neurons, other layers
    with pytest.raises(ValueError, match="other layers"):
        unit_order(lad, layout, activity=activity(regrouped))


def script(name):
    """A module from scripts/ablation/, which is not a package."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / f"scripts/ablation/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_package_readme_tables_summarise_each_kind_rule_and_stage():
    mod = script("testbed_truth")
    ladders = [Ladder("b", "random_neuron", (0.1, 0.2), seed=1),
               Ladder("b", "targeted_neuron", (0.1, 0.2), target="health", select="activity"),
               Ladder("b", "targeted_neuron", (0.1, 0.2), target="law", select="activity")]
    table = variants(ladders, {"b": "abc"})
    truth = []
    for v in table.itertuples():
        drop = -0.01 * v.stage * (2 if v.kind == "targeted_neuron" else 1)
        common = {"variant_id": v.variant_id, "ladder": v.ladder, "stage": v.stage,
                  "set": "mmlu_pro", "against": "base"}
        truth.append({**common, "level": "set", "subject": "all", "change": drop,
                      "q": 0.01 if v.stage == 2 else 0.5})
        for sub in ("health", "law"):
            truth.append({**common, "level": "subject", "subject": sub, "q": 0.5,
                          "change": drop * (5 if sub == v.target else 0.5)})
    truth = pd.DataFrame(truth)
    assert mod.change_rows(truth, table, "mmlu_pro")[2:] == [
        "| b | `random_neuron` | -1.0 (0/1) | -2.0 (1/1) |",
        "| b | `targeted_neuron`, `activity` | -2.0 (0/2) | -4.0 (2/2) |"]
    per = mod.own_and_other(truth, table)
    assert mod.targeted_rows(per)[2:] == [
        "| b | `activity` | all layers | -10.0 / -1.0 (2/2) | -20.0 / -2.0 (2/2) |"]
    assert mod.targeted_misses(per) == ("At stage 2 every targeted ladder hits its own subject "
                                        "harder than the others.")
    per.loc[(per.target == "law") & (per.stage == 2), "own"] = 0.0
    assert mod.targeted_misses(per) == ("At stage 2 these ladders hit the other subjects as hard "
                                        "as their own, or harder: b `activity` all layers: law.")
    steps = pd.DataFrame({"ladder": ["L1", "L1", "L2"], "stage": [2, 3, 2], "set": "mmlu_pro",
                          "against": "parent", "level": "set", "change": [0.004, -0.01, -0.02]})
    assert mod.rises(steps, "mmlu_pro") == ("In 1 of 2 ladders a stage scores higher than the "
                                            "stage before, by up to 0.4 points.")
    assert mod.rises(steps.assign(change=-0.01), "mmlu_pro").startswith("Every ladder")
    assert mod.rises(steps, "mmlu") == ""
    config = {"bases": {"b": {"repo": "org/b", "sha": "abc"}}}
    text = mod.contents(config, table, table[table.stage == 1], {"mmlu_pro": 100})
    assert "| b | `targeted_neuron`, `activity` | 2 (2 subjects; all layers) | 0.1, 0.2 | 2 |" \
        in text
    assert "| b | `random_neuron` | 1 | 0.1, 0.2 | 1 |" in text
    assert "Targeted ladders on MMLU-Pro" in mod.changes(truth, table, ["mmlu_pro"])
    assert mod.changes(truth.iloc[:0], table, ["mmlu_pro"]) == ""


def test_left_out_mmlu_questions_include_every_repeat_of_a_copy():
    mod = script("testbed_truth")
    stem = ("Which enzyme in saliva starts breaking starch down into simple sugars while food is "
            "still being chewed in the mouth")
    targets = pd.DataFrame({"question_id": ["p1"], "question": [stem],
                            "options": [list("abcdefghij")]})
    rows = pd.DataFrame({"question_id": ["m/1", "m/0", "m/2"],
                         "question": [stem, stem.upper(), "Which planet is largest?"],
                         "options": [("a", "b", "c", "d"), ("a", "b", "c", "d"),
                                     ("w", "x", "y", "z")]})
    got = mod.copies(targets, rows, "mmlu")
    assert list(got.question_id) == ["m/0", "m/1"]
    assert set(got.reason) == {"copies a targeting question (wording)"}
    assert set(got.set) == {"mmlu"}
    assert set(mod.copies(targets, rows, "mmlu_pro").set) == {"mmlu_pro"}


def test_variant_table_has_whole_seeds_and_the_readme_columns():
    mod = script("testbed_truth")
    table = variants([Ladder("b", "noise", (0.1,), seed=400),
                      Ladder("b", "targeted_neuron", (0.1,), target="law", select="activity")],
                     {"b": "abc"})
    rows = [{"variant_id": "b-base", "name": "b-base", "base": "b", "stage": 0,
             "mmlu_accuracy": 0.5}]
    rows += [{**v._asdict(), "n_units": None if v.kind == "noise" else 25, "mmlu_accuracy": 0.4}
             for v in table.itertuples(index=False)]
    df = mod.variant_table(rows, ["mmlu"])
    assert list(df.columns) == [*mod.VARIANT_COLUMNS, "mmlu_accuracy"]
    text = df.to_csv(index=False)
    assert ",400," in text and "400.0" not in text and ",25," in text
    assert df.variant_id.is_unique


def fake_results(folder, config, sets, n=8, seed=0):
    """A results folder as testbed_score.py writes it, with random answers to n questions."""
    table = variants(plan_ladders(config), {k: b["sha"] for k, b in config["bases"].items()})
    models = {f"{k}-base": ("base", b["sha"], None) for k, b in config["bases"].items()}
    models.update({r.name: (r.variant_id, config["bases"][r.base]["sha"], 6)
                   for r in table.itertuples(index=False)})
    rng = np.random.default_rng(seed)
    for name, (vid, sha, units) in models.items():
        (folder / name).mkdir(parents=True)
        (folder / name / "variant.json").write_text(json.dumps(
            {"variant_id": vid, "base_sha": sha, "n_units": units,
             "sets": {s: {"limit": None} for s in sets}}))
        for s in sets:
            pred = rng.integers(0, 4, n)
            pd.DataFrame({"question_id": [str(i) for i in range(n)], "pred": pred.astype(np.int8),
                          "correct": pred == 0}).to_parquet(folder / name / f"{s}.parquet")
    return table


def test_package_build_checks_each_models_record(tmp_path, monkeypatch):
    mod = script("testbed_truth")
    config = {"bases": {"b": {"repo": "org/b", "sha": "abc"}},
              "families": [{"base": "b", "kind": "random_neuron", "doses": [0.1, 0.2],
                            "seeds": {"start": 1, "count": 1}}]}
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    qs = pd.DataFrame({"question_id": [str(i) for i in range(8)], "subject": ["x", "y"] * 4})
    monkeypatch.setattr(mod, "LOADERS", {"mmlu": lambda: SimpleNamespace(rows=qs)})
    monkeypatch.setattr(mod, "left_out", lambda sets: pd.DataFrame(
        {"set": ["mmlu"], "question_id": ["7"], "reason": ["copies a targeting question"]}))
    results, out = tmp_path / "results", tmp_path / "package"
    table = fake_results(results, config, ["mmlu"])
    monkeypatch.setattr("sys.argv", ["testbed_truth.py", "--config", str(cfg), "--results",
                                     str(results), "--out", str(out), "--sets", "mmlu"])
    mod.main()
    v = pd.read_csv(out / "variants.csv")
    assert list(v.columns) == [*mod.VARIANT_COLUMNS, "mmlu_accuracy"]
    assert v.variant_id[0] == "b-base" and v.variant_id.is_unique
    text = pd.read_csv(out / "variants.csv", dtype=str)  # as written: 1 and 6, not 1.0 and 6.0
    assert set(text.seed.dropna()) == {"1"} and set(text.n_units.dropna()) == {"6"}
    npz = np.load(out / "responses_mmlu.npz")
    assert npz["correct"].shape == (3, 7)  # question 7 left out
    truth = pd.read_csv(out / "truth.csv")
    assert set(truth.reference[truth.against == "parent"]) == {"b-base", table.name[0]}
    # Answers that are not the planned model's stop the build instead of being relabelled.
    first = results / table.name[0] / "variant.json"
    good = json.loads(first.read_text())
    for bad in ({**good, "variant_id": "0123456789ab"}, {**good, "sets": {"mmlu": {"limit": 4}}}):
        first.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            mod.main()


def test_scoring_stops_on_unknown_ladders_bad_shards_and_other_runs(tmp_path):
    mod = script("testbed_score")
    lads = [Ladder("b", "random_neuron", (0.1,), seed=s) for s in (1, 2, 3)]
    assert [x.name for x in mod.selected(lads, "b-random_neuron-s2")] == ["b-random_neuron-s2"]
    assert mod.selected(lads, "none") == []
    assert [x.seed for x in mod.selected(lads, shard="1/2")] == [1, 3]
    for names, shard in (("b-random_neuron-s9", None), (None, "0/2"), (None, "3/2")):
        with pytest.raises(SystemExit):
            mod.selected(lads, names, shard)
    meta, batching = {"variant_id": "v1", "base_sha": "abc"}, {"batch_size": 32}
    folder = tmp_path / "m"
    assert mod.stored(folder, meta, batching, None, ["mmlu"]) is None
    folder.mkdir()
    mod.write_json({**meta, "batching": batching, "sets": {"mmlu": {"limit": None}}},
                   folder / "variant.json")
    assert mod.stored(folder, meta, batching, None, ["mmlu"])["variant_id"] == "v1"
    for m, b, limit in (({**meta, "variant_id": "v2"}, batching, None),
                        (meta, {"batch_size": 16}, None), (meta, batching, 1500)):
        with pytest.raises(SystemExit):
            mod.stored(folder, m, b, limit, ["mmlu"])
    (folder / "variant.json").unlink()
    (folder / "mmlu.parquet").write_text("")
    with pytest.raises(SystemExit):  # answers without their record
        mod.stored(folder, meta, batching, None, ["mmlu"])
    order = np.array([3, 1, 2])
    mod.save_order(tmp_path / "o.npy", order)
    mod.save_order(tmp_path / "o.npy", order)  # a resumed job, same ranking
    with pytest.raises(SystemExit):
        mod.save_order(tmp_path / "o.npy", np.array([3, 2, 1]))


def test_written_variants_are_listed_and_relisted(tmp_path, monkeypatch):
    mod = script("testbed_weights")
    base_dir = tmp_path / "base"
    tiny_model(layers=2).save_pretrained(base_dir, safe_serialization=True)
    monkeypatch.setattr(mod, "base_snapshot", lambda repo, sha: base_dir)
    config = {"bases": {"b": {"repo": "org/b", "sha": "abc", "dtype": "float32"}},
              "families": [{"base": "b", "kind": "random_neuron", "doses": [0.1, 0.2],
                            "seeds": {"start": 3, "count": 1}},
                           {"base": "b", "kind": "noise", "doses": [0.1],
                            "seeds": {"start": 5, "count": 1}}]}
    cfg, out = tmp_path / "config.yaml", tmp_path / "weights"
    cfg.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["testbed_weights.py", "--config", str(cfg), "--base", "b",
                                     "--per-kind", "1", "--out", str(out)])
    mod.main()
    lineage = pd.read_csv(out / "lineage.csv", dtype=str)
    assert tuple(lineage.columns) == mod.COLUMNS  # variant, model_repo, model_id, path first
    assert list(lineage.model_repo) == [f"testbed/{n}" for n in lineage.variant]
    assert len(lineage) == 3 and set(lineage.seed) == {"3", "5"}
    assert '"seed": 3,' in (out / lineage.variant[0] / "ablation.json").read_text()
    # A lineage table lost, or a row lost to a stopped job, is rebuilt without rewriting.
    (out / "lineage.csv").rename(out / "old.csv")
    mod.main()
    assert pd.read_csv(out / "lineage.csv", dtype=str).equals(lineage)
    # A base scored in another dtype than its files, or with another tokenizer, is refused.
    for extra in ({"dtype": "bfloat16"}, {"tokenizer": "elsewhere"}):
        cfg.write_text(yaml.safe_dump({**config, "bases": {"b": {**config["bases"]["b"],
                                                                   **extra}}}))
        with pytest.raises(SystemExit):
            mod.main()


def test_efficbench_map_joins_by_question_text():
    mod = script("efficbench_map")
    rows = pd.DataFrame({"question_id": ["s/0", "s/1", "s/2", "s/3"], "subject": "s",
                         "question": ["Two?", "One?", "Same?", "Same?"],
                         "options": [("a", "b", "c", "d")] * 4})
    keys = [mod.prompt_key(q, o) for q, o in zip(rows.question, rows.options, strict=True)]
    picks = pd.DataFrame({"subject": "s", "item_idx": [10, 11, 12, 13],
                          "key": [keys[1], keys[0], keys[2], keys[3]]})
    items = pd.DataFrame({"item_idx": [10, 11, 12, 13],
                          "item_id": ["s_0", "s_1", "s_2", "s_3"]})
    got = mod.build_map(rows, picks, items)
    assert list(got.item_idx) == [11, 10, 12, 13]
    assert list(got.duplicate_text) == [False, False, True, True]
