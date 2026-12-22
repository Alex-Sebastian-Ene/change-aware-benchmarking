import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from cabench.ablation import model_id, weight_specs, write_weights  # noqa: E402
from cabench.finetune import (  # noqa: E402
    Example,
    Settings,
    answer_loss,
    checkpoint_steps,
    checkpoint_tensors,
    clean_explanation,
    encode_all,
    hold_out,
    lr_at,
    medmcqa_rows,
    metamathqa_rows,
    micro_batches,
    overlapping,
    plan_steps,
    read_table,
    split_across,
    train,
)


def tiny_model(tied=False, layers=2):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=layers, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=128,
                                   tie_word_embeddings=tied)
    return transformers.Qwen2ForCausalLM(cfg).float()


class CharTokenizer:
    """One token per character; 1 ends a text, 0 pads, optionally a BOS token starts one."""

    eos_token_id, pad_token_id = 1, 0

    def __init__(self, bos=None):
        self.bos_token_id = bos

    def __call__(self, text, add_special_tokens=True):
        texts = [text] if isinstance(text, str) else list(text)
        ids = [[ord(c) % 50 + 3 for c in t] for t in texts]
        if add_special_tokens and self.bos_token_id is not None:
            ids = [[self.bos_token_id] + x for x in ids]
        return SimpleNamespace(input_ids=ids[0] if isinstance(text, str) else ids)


@pytest.mark.parametrize("raw,clean", [
    ("Ans. c. Congenital lobar emphysema", "Congenital lobar emphysema"),
    ("Ans. is 'b' i.e., Index myopia", "Index myopia"),
    ("Ans. is `c' i.e., Group III", "Group III"),
    ("Ans: aRef: Park, 17th ed", "Ref: Park, 17th ed"),
    ("Ans. (b) Mesangium", "Mesangium"),
    ("Ans. acute pancreatitis", "Ans. acute pancreatitis"),  # a word, not a letter
    ("Ans. ABO incompatibility", "Ans. ABO incompatibility"),
    ("Insulin acts\n on   muscle", "Insulin acts on muscle"),
    (None, ""),
])
def test_clean_explanation(raw, clean):
    assert clean_explanation(raw) == clean


def test_medmcqa_rows_are_plain_sentences():
    df = pd.DataFrame({"id": ["x1", "x2"], "question": ["Drug of choice for X is ", "Q2?"],
                       "opa": ["Alpha", "a"], "opb": ["Beta.", "b"], "opc": ["Gamma", "c"],
                       "opd": ["Delta", "d"], "cop": [1, 3], "choice_type": ["single"] * 2,
                       "exp": ["Ans. is 'b' i.e., Beta works.", None],
                       "subject_name": ["Pharmacology", "Dental"], "topic_name": [None, None]})
    rows = medmcqa_rows(df)
    assert rows.prompt.tolist() == ["Drug of choice for X is\n", "Q2?\n"]
    assert rows.target.tolist() == ["The correct answer is Beta. Beta works.",
                                    "The correct answer is d."]
    assert rows.options[0] == ["Alpha", "Beta.", "Gamma", "Delta"]
    assert rows.group.tolist() == rows.id.tolist() == ["x1", "x2"]
    with pytest.raises(ValueError):
        medmcqa_rows(df.assign(cop=[1, -1]))


def test_metamathqa_rows_put_the_final_answer_first():
    df = pd.DataFrame({
        "query": ["What is 2+3? ", "Find x.", "No final line", "Area?"],
        "response": ["2+3=5.\nThe answer is: 5", "So x = 7.\nThe answer is: 7.", "just text",
                     "The answer is in square units.\nIt is $\\boxed{12}$.The answer is: 12"],
        "type": ["GSM_AnsAug", "MATH_SV", "GSM_FOBAR", "MATH_AnsAug"],
        "original_question": ["What is 2+3?", "Solve for x", "Third", "Area?"],
    })
    rows = metamathqa_rows(df)
    assert rows.prompt.tolist() == ["What is 2+3?\n", "Find x.\n", "Area?\n"]
    assert rows.target.tolist() == [
        "The correct answer is 5. 2+3=5.", "The correct answer is 7. So x = 7.",
        "The correct answer is 12. The answer is in square units.\nIt is $\\boxed{12}$."]
    assert rows.group.tolist() == ["What is 2+3?", "Solve for x", "Area?"]
    assert rows.id.tolist() == ["metamathqa-0", "metamathqa-1", "metamathqa-3"]
    assert rows.options[0] == []


def test_hold_out_keeps_rewrites_of_one_problem_together():
    rows = pd.DataFrame({"id": range(12), "group": list("aabbbcdddeef")})
    rest, held = hold_out(rows, 4, seed=1)
    assert len(held) >= 4 and len(rest) + len(held) == 12
    assert set(held.group).isdisjoint(rest.group)


def test_read_table_reads_json_json_lines_and_parquet(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df.to_json(tmp_path / "t.json", orient="records")
    df.to_json(tmp_path / "t.jsonl", orient="records", lines=True)
    df.to_parquet(tmp_path / "t.parquet")
    for name in ("t.json", "t.jsonl", "t.parquet"):
        pd.testing.assert_frame_equal(read_table(tmp_path / name), df)


def test_overlapping_finds_copies_not_stock_wording():
    long_q = "The major concentrations of proprioceptive receptors providing information " \
             "about the position of the joint are located in the capsule"
    vitamins = ["Vitamin A", "Vitamin C", "Vitamin D", "Vitamin E"]
    test = pd.DataFrame({
        "question_id": [10, 11, 12],
        "question": [long_q, "Which of the following is false?",
                     "Which vitamin is a major lipid-soluble antioxidant in cell membranes?"],
        "options": [["the joint capsule and ligaments", "the masseter muscle"],
                    ["insulin lowers blood glucose", "glucagon raises blood glucose",
                     "adrenaline lowers heart rate", "x"],
                    vitamins + ["Vitamin K", "Vitamin B12"]],
    })
    items = pd.DataFrame({
        "id": ["copy", "stock", "stock-same", "reworded", "same-list", "fresh"],
        "question": [long_q.upper() + "?", "Which of the following is false:",
                     "Which of the following is FALSE",
                     "Which vitamin is the major lipid soluble antioxidant of cell membranes",
                     "A 45 year old woman notices her hair is thinning; which vitamin is low?",
                     "Insulin is made where"],
        "options": [["a", "b", "c", "d"],
                    ["vitamin c prevents scurvy", "iron deficiency causes anaemia", "x", "y"],
                    ["insulin lowers blood glucose", "adrenaline lowers heart rate",
                     "glucagon raises blood glucose", "z"],
                    vitamins, vitamins,
                    ["the pancreas islets", "the liver lobules", "x", "y"]],
    })
    found = overlapping(items, test).set_index("id")
    assert found.reason.to_dict() == {"copy": "wording", "stock-same": "stem and options",
                                      "reworded": "stem and options"}
    assert found.question_id.to_dict() == {"copy": 10, "stock-same": 11, "reworded": 12}


def contamination_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "finetune" / "contamination.py"
    spec = importlib.util.spec_from_file_location("contamination_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def copy_case():
    """A set whose question 1 is repeated as 2, plus a training item hidden inside question 4."""
    long_q = "The major concentrations of proprioceptive receptors providing information " \
             "about the position of the joint are located in the capsule"
    short_q = "Which nerve supplies the lateral rectus muscle of the eye and is commonly " \
              "injured in raised intracranial pressure"
    vitamins = ["Vitamin A", "Vitamin C", "Vitamin D", "Vitamin E"]
    rows = pd.DataFrame({
        "question_id": [1, 2, 3, 4, 5],
        "question": [long_q, long_q,
                     "Which vitamin is a major lipid-soluble antioxidant in cell membranes?",
                     "A 40 year old man presents after a fall from a ladder with headache, "
                     "vomiting and double vision on looking to the left, and his scan shows a "
                     "large clot. " + short_q + "?",
                     "What is the capital of France?"],
        "options": [["the joint capsule and ligaments", "the masseter muscle"]] * 2
        + [vitamins + ["Vitamin K", "Vitamin B12"],
           ["abducens", "trochlear", "oculomotor", "facial"],
           ["Paris", "Lyon", "Nice", "Lille"]],
    })
    items = pd.DataFrame({
        "id": ["t-long", "t-stem", "t-short", "t-unrelated"],
        "question": [long_q.upper() + "?",
                     "Which vitamin is the major lipid soluble antioxidant of cell membranes",
                     short_q, "Insulin is made where"],
        "options": [["a", "b", "c", "d"], vitamins, ["optic", "abducent nerve", "vagus", "x"],
                    ["the pancreas islets", "the liver lobules", "x", "y"]],
    })
    return items, rows


def test_overlapping_names_the_smallest_question_among_equal_matches():
    items, rows = copy_case()
    for order in (rows, rows.iloc[::-1]):
        found = overlapping(items, order).set_index("id")
        assert found.question_id.to_dict() == {"t-long": 1, "t-stem": 3, "t-short": 4}


def test_contamination_finds_every_repeat_from_both_sides():
    script = contamination_script()
    items, rows = copy_case()
    assert script.could_match(items, rows).tolist() == [True, True, True, False]
    found = script.copied_questions(items, rows)
    assert found.to_dict("list") == {
        "question_id": ["1", "2", "3", "4"],
        "id": ["t-long", "t-long", "t-stem", "t-short"],
        "reason": ["wording", "wording", "stem and options", "wording"],
    }
    # Each side alone misses one: the training side names only one of the repeats 1 and 2,
    # and question 4 holds t-short but is mostly other words, so only that side finds it.
    assert 2 not in set(overlapping(items, rows).question_id)
    questions = rows.assign(id=rows.question_id.astype(str))
    training = items.rename(columns={"id": "question_id"})
    assert "4" not in set(overlapping(questions, training).id)


@pytest.mark.parametrize("bos", [None, 2])
def test_encode_all_scores_only_the_answer(bos):
    tok = CharTokenizer(bos)
    start = [bos] if bos else []
    examples, dropped = encode_all(tok, ["ab\n", "abcdefg\n"], ["XY", "Z"], max_tokens=7)
    first = examples[0]
    answer = tok("XY", False).input_ids + [1]
    assert first.input_ids.tolist() == start + tok("ab\n", False).input_ids + answer
    assert first.labels.tolist() == [-100] * (len(start) + 3) + answer
    assert dropped == 1 and len(examples) == 1  # the second prompt fills all 7 tokens


def test_steps_cover_each_example_once_and_pad_little():
    steps = plan_steps(10, 4, seed=3)
    assert len(steps) == 2 and len(set(np.concatenate(steps))) == 8  # a part step is dropped
    assert [s.tolist() for s in steps] == [s.tolist() for s in plan_steps(10, 4, seed=3)]
    examples = [Example(np.arange(3, 3 + n), np.array([-100] + list(range(4, 3 + n))))
                for n in (2, 5, 3, 4)]
    (ids, mask, labels), (ids2, _, _) = micro_batches(examples, [0, 1, 2, 3], 10, pad_id=0)
    assert ids.shape == (2, 5) and ids2.shape == (2, 3)  # longest first, at most 10 tokens
    assert mask[1].tolist() == [1, 1, 1, 1, 0] and labels[1, 4].item() == -100
    assert [b[0].shape for b in micro_batches(examples, [0, 1, 2, 3], 6, 0)] == [
        (1, 5), (1, 4), (2, 3)]


def test_learning_rate_warms_up_then_decays():
    rates = [lr_at(s, 100, 1e-5, 10, 0.1) for s in range(100)]
    assert rates[0] == pytest.approx(1e-6) and rates[9] == pytest.approx(1e-5)
    after = rates[9:]
    assert rates[-1] == pytest.approx(1e-6) and after == sorted(after, reverse=True)


def test_answer_loss_is_the_usual_loss_over_answer_tokens():
    model = tiny_model()
    ids = torch.tensor([[5, 6, 7, 8, 9], [5, 6, 7, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    labels = torch.tensor([[-100, -100, 7, 8, 9], [-100, 6, 7, -100, -100]])
    total, n = answer_loss(model, ids, mask, labels)
    expected = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert n == 5 and (total / n).item() == pytest.approx(expected.item(), rel=1e-5)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_split_layers_train_like_the_whole_model(tied, checkpointing):
    # On the CPU both "GPUs" are one device, so this checks that the placement, the hooks
    # that move inputs and gradient checkpointing leave the computation unchanged. The moves
    # between real GPUs are exercised by the Iridis timing run.
    whole = tiny_model(tied, layers=4)
    split = copy.deepcopy(whole)
    cpu = torch.device("cpu")
    assert split_across(split, [cpu, cpu]) == [2, 2]
    assert split_across(tiny_model(tied, layers=4), [cpu] * 3) == [1, 2, 1]
    assert all(len(m._forward_pre_hooks) == 1 for m in (*split.model.layers, split.lm_head))
    if checkpointing:
        split.gradient_checkpointing_enable()
    ids = torch.tensor([[5, 6, 7, 8, 9], [5, 6, 7, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    labels = torch.tensor([[-100, -100, 7, 8, 9], [-100, 6, 7, -100, -100]])
    losses = []
    for model in (whole, split):
        model.train()
        loss, n = answer_loss(model, ids, mask, labels)
        (loss / n).backward()
        losses.append(loss.item())
    assert losses[0] == pytest.approx(losses[1], rel=1e-6)
    for (name, a), b in zip(whole.named_parameters(), split.parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-7), name


def test_training_lowers_the_loss_and_saves_on_schedule():
    model = tiny_model()
    tok = CharTokenizer()
    examples, _ = encode_all(tok, ["q1\n", "q2\n", "q3\n", "q4\n"] * 2,
                             ["aa", "bb", "cc", "dd"] * 2, max_tokens=16)
    steps = plan_steps(len(examples), 4, seed=0) * 20  # 40 steps over the same 8 examples
    settings = Settings(batch_size=4, micro_batch_tokens=16, max_tokens=16, lr=1e-2,
                        warmup_steps=2)
    saved = []
    history = train(model, examples, steps, settings, torch.device("cpu"), pad_id=0,
                    on_checkpoint=saved.append, checkpoint_at=[2, 40], log=lambda s: None)
    assert history[-1]["loss"] < 0.5 * history[0]["loss"]
    assert saved == [2, 40] and model.training


def test_checkpoint_steps_and_settings():
    assert checkpoint_steps([50, 150, "end", 9999], total=2800) == [50, 150, 2800]
    assert checkpoint_steps([50, "end"], total=40) == [40]
    with pytest.raises(ValueError):
        Settings.from_config({"train": {"learning_rate": 1e-5}})
    with pytest.raises(ValueError):
        Settings(micro_batch_tokens=256, max_tokens=512)
    with pytest.raises(ValueError):
        Settings(gpus=0)


@pytest.mark.parametrize("tied", [False, True])
def test_written_checkpoint_loads_with_the_trained_weights(tmp_path, tied):
    base = tmp_path / "base"
    tiny_model(tied).to(torch.bfloat16).save_pretrained(base)
    trained = tiny_model(tied)
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(0.01)
    specs = weight_specs(base)
    assert ("lm_head.weight" in specs) is not tied and {d for d, _ in specs.values()} == {"BF16"}
    tensors = checkpoint_tensors(trained, specs)
    record = write_weights(base, tmp_path / "ck", tensors, {"variant": "ck", "step": 3})

    out = tmp_path / "ck" / "model"
    assert record["model_id"] == model_id(out) != model_id(base)
    assert json.loads((tmp_path / "ck" / "finetune.json").read_text())["step"] == 3
    assert (out / "config.json").read_bytes() == (base / "config.json").read_bytes()
    loaded = transformers.Qwen2ForCausalLM.from_pretrained(out).state_dict()
    for name, t in tensors.items():
        assert torch.equal(loaded[name].to(torch.bfloat16), t), name
    with pytest.raises(FileExistsError):
        write_weights(base, tmp_path / "ck", tensors, {})
    wrong = {**tensors, "model.norm.weight": tensors["model.norm.weight"].float()}
    with pytest.raises(ValueError):
        write_weights(base, tmp_path / "ck2", wrong, {})
    assert not (tmp_path / "ck2").exists()
