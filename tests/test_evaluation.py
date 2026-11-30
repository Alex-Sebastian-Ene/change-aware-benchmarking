from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from cabench.evaluation import (  # noqa: E402
    COLUMNS,
    PrefixReuse,
    QuestionSet,
    cut_reply,
    encode_exam,
    encode_training,
    evaluate_exam,
    evaluate_training,
    gsm8k_answer,
    gsm8k_target,
    letter_choices,
    mmlu_text,
    qa_text,
    same_number,
    score_choices,
    training_prompt,
    with_shots,
)


class CharTokenizer:
    """One token per character; 1 ends a text, 0 pads, optionally a BOS token starts one."""

    eos_token_id, pad_token_id = 1, 0

    def __init__(self, bos=None):
        self.bos_token_id = bos

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) % 50 + 3 for c in text]
        if add_special_tokens and self.bos_token_id is not None:
            ids = [self.bos_token_id] + ids
        return SimpleNamespace(input_ids=ids)


def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=256)
    return transformers.Qwen2ForCausalLM(cfg).float().eval()


def question_rows(n=6):
    return pd.DataFrame({
        "question_id": [str(i) for i in range(n)],
        "subject": ["health", "law"] * (n // 2),
        "topic": "",
        "question": [f"Which item number {i}?" for i in range(n)],
        "options": [("alpha", "beta.", "gamma ray")] * n,
        "answer": [i % 3 for i in range(n)],
        "context": "",
    })[COLUMNS]


def test_question_texts_follow_lm_eval():
    assert mmlu_text(" What is 2+2? ", ["3", "4"]) == "What is 2+2?\nA. 3\nB. 4\nAnswer:"
    assert (qa_text("Q?", ["w", "x", "y", "z"])
            == "Question: Q?\nChoices:\nA. w\nB. x\nC. y\nD. z\nAnswer:")
    assert with_shots(["s1 A", "s2 B"], "q", "H\n\n") == "H\n\ns1 A\n\ns2 B\n\nq"
    assert letter_choices({"options": ("a", "b", "c")}) == [" A", " B", " C"]


def test_medical_questions_by_set():
    rows = question_rows()
    assert set(QuestionSet("mmlu_pro", rows, str, letter_choices).medical().subject) == {"health"}
    mmlu = rows.assign(subject=["anatomy", "high_school_physics"] * 3)
    assert set(QuestionSet("mmlu", mmlu, str, letter_choices).medical().subject) == {"anatomy"}
    assert len(QuestionSet("medqa", rows, str, letter_choices).medical()) == len(rows)


def test_exam_encoding_moves_trailing_spaces_to_the_choice():
    tok = CharTokenizer()
    ctx, conts = encode_exam(tok, "Q: x ", ["y", "zz"])
    assert ctx == tok("Q: x").input_ids
    assert conts == [tok(" y").input_ids, tok(" zz").input_ids]


def test_training_encoding_matches_the_training_text():
    tok = CharTokenizer(bos=2)
    row = {"question": " Which vitamin? ", "options": ("Vitamin C.", "Iron"), "context": ""}
    ctx, conts, chars = encode_training(tok, row)
    plain = CharTokenizer()
    assert ctx + conts[0] == [2] + plain("Which vitamin?\n").input_ids + plain(
        "The correct answer is Vitamin C.").input_ids
    assert chars == [len(" Vitamin C."), len(" Iron.")]
    assert training_prompt({"question": "Q", "context": "An abstract."}) == "An abstract.\nQ\n"


def test_prefix_reuse_matches_a_full_forward_pass():
    model = tiny_model()
    reuse = PrefixReuse(model, "cpu", min_shared=4)
    shared = list(range(3, 40))
    seqs = [shared + [5, 6, 7], shared + [8, 9, 10, 11], shared + [8, 9],  # one token left
            [4] * 10 + [5],  # shares nothing: starts afresh
            shared + [5]]
    with torch.no_grad():
        for s in seqs:
            got = reuse.last_logits(s)
            want = model(input_ids=torch.tensor([s])).logits[0, -1].float()
            assert torch.allclose(got, want, atol=1e-5)
            assert reuse.cache.get_seq_length() == len(s)


def test_score_choices_sums_each_continuation():
    model = tiny_model()
    ctx, conts = [3, 4, 5, 6], [[7], [8, 9, 10], [11, 12]]
    with torch.no_grad():
        got = score_choices(model, ctx, conts, "cpu")
        for c, g in zip(conts, got, strict=True):
            logp = torch.log_softmax(model(input_ids=torch.tensor([ctx + c])).logits[0], -1)
            want = sum(float(logp[len(ctx) - 1 + j, t]) for j, t in enumerate(c))
            assert g == pytest.approx(want, abs=1e-5)


@pytest.mark.parametrize("choices", [
    lambda r: ["A", "B", "C"],  # one token each: last-position logits, examples reused
    lambda r: [" A", " B", " C"],  # two tokens each with this tokenizer: scored in a batch
])
def test_evaluate_exam_answers_with_the_most_likely_option(choices):
    model, tok = tiny_model(), CharTokenizer()
    qs = QuestionSet("mmlu_pro", question_rows(),
                     lambda r: "Worked examples, the same for all.\n\n" + r["question"]
                     + "\nAnswer:",
                     choices)
    df, check = evaluate_exam(model, tok, qs, qs.rows, "cpu", check_reuse=4)
    assert list(df.question_id) == list(qs.rows.question_id)
    assert (df.pred == [int(np.argmax(ll)) for ll in df.ll]).all()
    assert (df.correct == (df.pred == df.answer)).all()
    with torch.no_grad():
        ctx, conts = encode_exam(tok, qs.exam_prompt(qs.rows.iloc[2]),
                                 choices(qs.rows.iloc[2]))
        want = score_choices(model, ctx, conts, "cpu")
    if len(conts[0]) == 1:  # log-probabilities over the vocabulary, as lm-eval
        assert check == {"reuse_checked": 4, "reuse_max_diff": pytest.approx(0, abs=1e-5),
                         "reuse_same_answer": 4}
    else:
        assert check == {}
    assert df.ll[2] == pytest.approx(list(want), abs=1e-5)


def test_evaluate_training_takes_the_best_per_character():
    model, tok = tiny_model(), CharTokenizer()
    rows = question_rows()
    df = evaluate_training(model, tok, "medqa", rows, "cpu")
    per_char = [np.array(ll) / np.array(ch) for ll, ch in zip(df.ll, df.chars, strict=True)]
    assert (df.pred == [int(np.argmax(x)) for x in per_char]).all()
    assert (df.pred_total == [int(np.argmax(ll)) for ll in df.ll]).all()
    assert df.chars[0] == [len(" alpha."), len(" beta."), len(" gamma ray.")]


@pytest.mark.parametrize("reply,answer,rule", [
    ("She makes 9 * 2 = $18.\n#### 18", "18", "####"),
    ("The correct answer is 1,000. First, 10 * 100 = 1000", "1000", "stated"),
    ("The answer is: $42.50", "42.50", "stated"),
    ("So the total is 7 + 5 = 12 apples.", "12", "last number"),
    ("no idea", None, "none"),
])
def test_gsm8k_answer(reply, answer, rule):
    assert gsm8k_answer(reply) == (answer, rule)


def test_gsm8k_helpers():
    assert gsm8k_target("Half is <<4/2=2>>2.\n#### 1,234") == "1234"
    assert same_number("42.50", "42.5") and not same_number(None, "1")
    assert not same_number("seven", "7")
    assert cut_reply(" 3 + 4 = 7\n#### 7\nQuestion: next") == "3 + 4 = 7\n#### 7"
    assert cut_reply("a\n\nb") == "a"
