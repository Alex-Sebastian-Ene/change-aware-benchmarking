import json
import re

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from cabench.ablation import (  # noqa: E402
    Layout,
    append_lineage,
    model_id,
    n_units,
    param_name,
    plan,
    select_units,
    target_scores,
    unit_columns,
    write_variant,
    zeroed_units,
)
from cabench.ablation_scoring import (  # noqa: E402
    Question,
    ablated,
    answers,
    attribution,
    build_context,
    encode_pair,
    prepare_questions,
)


def tiny_model(dtype=torch.float32):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=128)
    model = transformers.Qwen2ForCausalLM(cfg).to(dtype).eval()
    model.requires_grad_(False)
    return model, Layout.from_config(cfg.to_dict())


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0]


def test_layout_counts_and_columns():
    _, layout = tiny_model()
    assert (layout.layers, layout.heads, layout.head_dim, layout.neurons) == (2, 4, 8, 48)
    assert layout.total("head") == 8 and layout.total("neuron") == 96
    assert [a.tolist() for a in layout.locate("head", [0, 5])] == [[0, 1], [0, 1]]
    assert unit_columns(layout, "head", [1]).tolist() == list(range(8, 16))
    assert param_name("neuron", 1) == "model.layers.1.mlp.down_proj.weight"
    with pytest.raises(ValueError):
        layout.locate("head", [8])


def test_doses_are_nested_and_seeded():
    _, layout = tiny_model()
    assert [n_units(d, 96) for d in (0, 0.001, 0.05, 1)] == [0, 1, 5, 96]
    config = {"name": "t", "groups": [
        {"unit": "neuron", "selection": "random", "doses": [0.05, 0.2], "seeds": [0, 1]},
        {"unit": "head", "selection": "random", "doses": [0.25]},
    ]}
    specs = {s.name: s for s in plan(config)}
    assert set(specs) == {"t-neuron-random-d0.05-s0", "t-neuron-random-d0.2-s0",
                          "t-neuron-random-d0.05-s1", "t-neuron-random-d0.2-s1",
                          "t-head-random-d0.25-s0"}
    small = set(select_units(specs["t-neuron-random-d0.05-s0"], layout))
    big = set(select_units(specs["t-neuron-random-d0.2-s0"], layout))
    assert len(small) == 5 and len(big) == 19 and small < big  # nested within a draw
    assert small != set(select_units(specs["t-neuron-random-d0.05-s1"], layout))
    assert small == set(select_units(specs["t-neuron-random-d0.05-s0"], layout))
    with pytest.raises(ValueError):
        plan({"name": "t", "groups": [{"unit": "neuron", "selection": "random", "doses": [1.5]}]})


def test_contrast_targets_subject_specific_units():
    rows = []
    for unit_id, (target, other) in enumerate([(5.0, 5.0), (3.0, 0.0), (1.0, 0.0), (0.0, 0.0)]):
        rows += [("neuron", unit_id, "health", target), ("neuron", unit_id, "law", other),
                 ("neuron", unit_id, "math", other)]
    scores = pd.DataFrame(rows, columns=["unit", "unit_id", "category", "attribution"])
    plain = target_scores(scores, "neuron", "health", contrast=False)
    contrast = target_scores(scores, "neuron", "health", contrast=True)
    assert plain.idxmax() == 0  # matters for everything
    assert contrast.idxmax() == 1  # matters for health only
    with pytest.raises(ValueError):
        target_scores(scores, "neuron", "history")


@pytest.mark.parametrize("unit,unit_id", [("head", 5), ("neuron", 60)])
def test_zeroing_removes_exactly_that_unit(unit, unit_id):
    model, layout = tiny_model()
    ids = [3, 9, 27, 1, 40, 7]
    before = logits(model, ids)
    layer, index = (int(v[0]) for v in layout.locate(unit, [unit_id]))
    cols = torch.as_tensor(unit_columns(layout, unit, [index]))

    def drop(mod, args):
        x = args[0].clone()
        x[..., cols] = 0
        return (x,)

    module = model.get_submodule(param_name(unit, layer).removesuffix(".weight"))
    handle = module.register_forward_pre_hook(drop)
    expected = logits(model, ids)  # the unit's output removed at run time
    handle.remove()
    with ablated(model, layout, unit, [unit_id]):
        got = logits(model, ids)  # the unit's weights zeroed
    torch.testing.assert_close(got, expected)
    assert not torch.allclose(got, before)
    torch.testing.assert_close(logits(model, ids), before)  # restored exactly


def test_attribution_is_the_loss_slope():
    model, layout = tiny_model(torch.float64)
    q = Question(1, "health", (3, 9, 27, 1, 40, 7, 12), (10, 11, 12, 13), 2)
    scores = attribution(model, [q], layout, "cpu").set_index(["unit", "unit_id"]).attribution

    def slope(unit, unit_id):
        """d loss / d s when the unit's output is multiplied by s, at s = 1, by autograd.

        (Finite differences are too noisy here: RMSNorm runs in float32 even in a float64 model.)
        """
        layer, index = (int(v[0]) for v in layout.locate(unit, [unit_id]))
        cols = torch.as_tensor(unit_columns(layout, unit, [index]))
        s = torch.ones((), dtype=torch.float64, requires_grad=True)

        def scale(mod, args):
            x = args[0].clone()
            x[..., cols] = x[..., cols] * s
            return (x,)

        module = model.get_submodule(param_name(unit, layer).removesuffix(".weight"))
        handle = module.register_forward_pre_hook(scale)
        with torch.enable_grad():
            out = model(input_ids=torch.tensor([q.input_ids])).logits[0, -1, list(q.option_ids)]
            loss = torch.nn.functional.cross_entropy(out.float()[None], torch.tensor([q.answer]))
            loss.backward()
        handle.remove()
        return s.grad.item()

    for unit, unit_id in [("head", 0), ("head", 6), ("neuron", 3), ("neuron", 77)]:
        assert scores[(unit, unit_id)] == pytest.approx(-slope(unit, unit_id), rel=1e-4, abs=1e-9)
    assert scores.loc["head"].abs().sum() > 0 and scores.loc["neuron"].abs().sum() > 0


def test_write_variant_and_lineage(tmp_path):
    model, layout = tiny_model()
    base = tmp_path / "base"
    model.save_pretrained(base)
    meta = {"variant": "t-head-random-d0.25-s0", "base_repo": "tiny", "base_sha": "0" * 40}
    record = write_variant(base, tmp_path / "v1", layout, "head", [1, 6], meta)

    saved = json.loads((tmp_path / "v1" / "ablation.json").read_text())
    assert saved["unit_ids"] == [1, 6] and saved["model_id"] == record["model_id"]
    assert zeroed_units(tmp_path / "v1" / "model", layout, "head").tolist() == [1, 6]
    assert zeroed_units(base, layout, "head").size == 0
    assert record["model_id"] == model_id(tmp_path / "v1" / "model") != model_id(base)
    assert re.fullmatch(r"[0-9a-f]{40}", record["model_id"])
    loaded = transformers.Qwen2ForCausalLM.from_pretrained(tmp_path / "v1" / "model")
    ids = [3, 9, 27, 1]
    with ablated(model, layout, "head", [1, 6]):
        torch.testing.assert_close(logits(loaded, ids), logits(model, ids))
    with pytest.raises(FileExistsError):
        write_variant(base, tmp_path / "v1", layout, "head", [1], meta)

    table = tmp_path / "lineage.csv"
    append_lineage(table, {**record, "model_repo": "ablation/x", "path": "p"})
    with pytest.raises(ValueError):
        append_lineage(table, record)
    assert pd.read_csv(table).model_id.tolist() == [record["model_id"]]


def test_write_variant_rejects_a_bad_write(tmp_path, monkeypatch):
    model, layout = tiny_model()
    base = tmp_path / "base"
    model.save_pretrained(base)
    monkeypatch.setattr("cabench.ablation.zero_units", lambda *args: 0)  # zeroes nothing
    with pytest.raises(RuntimeError, match="exactly the chosen"):
        write_variant(base, tmp_path / "v", layout, "neuron", [3, 50], {"variant": "v"})
    assert not (tmp_path / "v").exists()  # never looks finished


def test_model_id_known_value(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hello")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"\x00\x01")
    # Same value as cabench.harness.verify.local_model_id, which checks it before an evaluation.
    assert model_id(tmp_path) == "cf1abfdb412a3c71fde9223c66e9a08bdb66d7d4"


def test_answers_follow_the_highest_option():
    model, _ = tiny_model()
    q = Question(7, "law", (3, 9, 27), (10, 11, 12), 0)
    last = logits(model, list(q.input_ids))[-1, list(q.option_ids)]
    got = answers(model, [q], "cpu")
    assert got.pred.item() == int(last.argmax())
    assert got.correct.item() == (int(last.argmax()) == 0)


class PieceTokenizer:
    """Splits into ' X' letters, words and whitespace, like a BPE that merges ' A'."""

    def __init__(self, split_letters=False):
        self.vocab = {}
        self.pattern = r"\s|\S+" if split_letters else r" [A-Z](?![a-z])| ?[^\s]+|\s"

    def __call__(self, text, add_special_tokens=False):
        pieces = re.findall(self.pattern, text)
        return {"input_ids": [self.vocab.setdefault(p, len(self.vocab)) for p in pieces]}


def test_prompts_copy_the_pinned_task():
    shot = {"question": "1+1?", "options": ["1", "2"], "answer": "B"}
    doc = {"question": "2+2?", "options": ["3", "4", "5"], "answer": "B", "answer_index": 1,
           "question_id": 9, "category": "math"}
    expected = "1+1?\nA. 1\nB. 2\nAnswer: B\n\n2+2?\nA. 3\nB. 4\nC. 5\nAnswer:"
    assert build_context(doc, [shot]) == expected
    ctx, cont = encode_pair(PieceTokenizer(), "Answer: ", "A")
    assert len(cont) == 1  # the trailing space moved onto the option, as lm-eval does
    qs = prepare_questions(PieceTokenizer(), pd.DataFrame([doc]), [shot])
    assert qs[0].answer == 1 and len(set(qs[0].option_ids)) == 3
    with pytest.raises(ValueError):
        prepare_questions(PieceTokenizer(split_letters=True), pd.DataFrame([doc]), [shot])


def test_base_snapshot_accepts_a_snapshot_without_docs(monkeypatch):
    import huggingface_hub

    from cabench.ablation import MODEL_FILES, base_snapshot

    class IncompleteSnapshotError(Exception):
        pass

    def fake(repo, revision, local_files_only, allow_patterns=None):
        assert local_files_only
        if allow_patterns is None:
            raise IncompleteSnapshotError("README.md is missing")
        assert allow_patterns == MODEL_FILES
        return f"/cache/{repo}/{revision}"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    assert base_snapshot("org/model", "abc").as_posix() == "/cache/org/model/abc"


def test_load_tokenizer_mends_only_mistrals_own(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    from cabench.ablation import load_tokenizer

    asked = []
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda folder, **options: asked.append(options))
    load_tokenizer(tmp_path)
    (tmp_path / "tekken.json").write_text("{}")
    load_tokenizer(str(tmp_path))
    assert asked == [{}, {"fix_mistral_regex": True}]


@pytest.mark.parametrize("space_first", [False, True])
def test_load_tokenizer_starts_a_text_as_the_models_own_file_does(tmp_path, space_first):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, normalizers

    from cabench.ablation import load_tokenizer

    own = Tokenizer(models.BPE({"<unk>": 0, "\u2581": 1, "A": 2, "\u2581A": 3}, [("\u2581", "A")],
                               unk_token="<unk>"))
    first = [normalizers.Prepend("\u2581")] if space_first else []
    own.normalizer = normalizers.Sequence([*first, normalizers.Replace(" ", "\u2581")])
    own.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "LlamaTokenizer", "unk_token": "<unk>"}')
    ids = load_tokenizer(tmp_path)("A A", add_special_tokens=False)["input_ids"]
    assert ids == ([3, 3] if space_first else [2, 3])
