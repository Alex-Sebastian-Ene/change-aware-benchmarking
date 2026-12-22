"""Our own evaluation of the fine-tuned checkpoints, their base models and the ablation copies:
MMLU-Pro by subject, medical question sets and other benchmarks (forgetting study, owner
S. Ene).

The pinned harness (Joe's) can't load local checkpoints yet, so this scores them directly.
Its numbers are diagnostic. The official matrix still comes from the pinned harness, and the
two can be compared question by question once it runs.

Question sets, each pinned to a dataset revision (SETS):
- mmlu_pro: the 12,032 test questions. Subject is the category, topic the source subject
  (MMLU's for most of health, biology and psychology). The prompt is the pinned leaderboard
  task's, word for word (cabench.ablation_scoring).
- mmlu: 14,042 test questions in 57 subjects, after five worked examples of the same subject
  from its dev split (lm-eval's mmlu prompt).
- medmcqa: the 4,183 validation questions; subject is the specialty, topic the topic. Dental
  was left out of training. Five worked examples from the training split.
- medqa: 1,273 US medical licensing exam questions with four options; five worked examples
  from its dev split.
- pubmedqa: 1,000 expert-labelled questions on research abstracts, answered yes, no or maybe,
  without examples (lm-eval's pubmedqa prompt).
- gsm8k: 1,319 maths word problems. The first five are the worked examples, the other 1,314
  are scored.

Formats:
- "exam": the multiple-choice prompts above. The answer is the option whose letter (for
  PubMedQA, word) is most likely after "Answer:", as lm-eval's acc.
- "training": the fine-tunes' training format (cabench.finetune): the question, then "The
  correct answer is <option text>.", without examples, on the medical questions only
  (QuestionSet.medical). The answer is the option with the highest log-likelihood per
  character; the total per option is kept too.
- GSM8K generates a worked answer greedily. The answer is the number after "####", else after
  "The answer is", else the last number in the reply.

Prompts in one set start with the same worked examples, so PrefixReuse runs those tokens once
and then only each question's own tokens. That changes how much is computed, not the result
beyond floating-point rounding (evaluate_exam's check_reuse measures it).
"""

import re
import string
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cabench.ablation_scoring import MMLU_PRO_REPO, MMLU_PRO_SHA, build_context, load_mmlu_pro
from cabench.finetune import ANSWER, _bos

LETTERS = string.ascii_uppercase
SETS = {  # name -> (dataset repository, pinned revision)
    "mmlu_pro": (MMLU_PRO_REPO, MMLU_PRO_SHA),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe"),
    "medmcqa": ("openlifescienceai/medmcqa", "91c6572c454088bf71b679ad90aa8dffcd0d5868"),
    "medqa": ("GBaker/MedQA-USMLE-4-options-hf", "17af9355ef89fba60de966eabaeba797c695f86e"),
    "pubmedqa": ("qiaojin/PubMedQA", "9001f2853fb87cab8d220904e0de81ac6973b318"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
}
# MMLU's medical subjects: MultiMedQA's six, plus the other three MMLU-Pro's health draws on.
MMLU_MEDICAL = ("anatomy", "clinical_knowledge", "college_biology", "college_medicine",
                "medical_genetics", "professional_medicine", "nutrition", "virology",
                "human_aging")
N_SHOTS = 5
COLUMNS = ["question_id", "subject", "topic", "question", "options", "answer", "context"]


@dataclass
class QuestionSet:
    """Questions as rows of COLUMNS, and how the exam format asks one."""

    name: str
    rows: pd.DataFrame
    exam_prompt: Callable[[dict], str]
    exam_choices: Callable[[dict], list[str]]

    def medical(self) -> pd.DataFrame:
        """The questions also scored in the training format."""
        if self.name == "mmlu_pro":
            return self.rows[self.rows.subject == "health"]
        if self.name == "mmlu":
            return self.rows[self.rows.subject.isin(MMLU_MEDICAL)]
        if self.name in ("medmcqa", "medqa", "pubmedqa"):
            return self.rows
        return self.rows.iloc[:0]


def _files(name: str, pattern: str) -> list[Path]:
    """The set's files matching `pattern` at its pinned revision (the Hugging Face cache)."""
    from huggingface_hub import snapshot_download

    repo, sha = SETS[name]
    root = Path(snapshot_download(repo, repo_type="dataset", revision=sha,
                                  allow_patterns=[pattern]))
    files = sorted(root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {pattern} in {repo}@{sha}")
    return files


def _parquet(name: str, pattern: str) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in _files(name, pattern)], ignore_index=True)


def choices_text(options) -> str:
    return "".join(f"{LETTERS[i]}. {o}\n" for i, o in enumerate(options))


def mmlu_text(question: str, options) -> str:
    """lm-eval's mmlu question: the question, lettered options, "Answer:"."""
    return f"{question.strip()}\n{choices_text(options)}Answer:"


def qa_text(question: str, options) -> str:
    """lm-eval's medmcqa and medqa_4options question."""
    return f"Question: {question}\nChoices:\n{choices_text(options)}Answer:"


def with_shots(shots: list[str], text: str, header: str = "") -> str:
    """Worked examples, then the question, separated by blank lines (lm-eval's default)."""
    return header + "\n\n".join([*shots, text])


def letter_choices(row: dict) -> list[str]:
    return [f" {LETTERS[i]}" for i in range(len(row["options"]))]


def mmlu_pro_set() -> QuestionSet:
    test, fewshot = load_mmlu_pro("test"), load_mmlu_pro("validation").to_dict("records")
    rows = pd.DataFrame({
        "question_id": test.question_id.astype(str),
        "subject": test.category,
        "topic": test.src.str.replace(r"-\d+$", "", regex=True),
        "question": test.question,
        "options": [tuple(o) for o in test.options],
        "answer": test.answer_index.astype(int),
        "context": "",
    })

    def prompt(r: dict) -> str:
        return build_context({"question": r["question"], "options": list(r["options"])},
                             fewshot)

    return QuestionSet("mmlu_pro", rows, prompt, letter_choices)


def mmlu_set() -> QuestionSet:
    test, dev = _parquet("mmlu", "all/test-*.parquet"), _parquet("mmlu", "all/dev-*.parquet")
    k = test.groupby("subject").cumcount()
    rows = pd.DataFrame({
        "question_id": test.subject + "/" + k.astype(str),
        "subject": test.subject,
        "topic": "",
        "question": test.question,
        "options": [tuple(c) for c in test.choices],
        "answer": test.answer.astype(int),
        "context": "",
    })
    shots = {s: [mmlu_text(q, c) + " " + LETTERS[int(a)]
                 for q, c, a in zip(g.question, g.choices, g.answer, strict=True)][:N_SHOTS]
             for s, g in dev.groupby("subject")}

    def prompt(r: dict) -> str:
        header = ("The following are multiple choice questions (with answers) about "
                  f"{r['subject'].replace('_', ' ')}.\n\n")
        return with_shots(shots[r["subject"]], mmlu_text(r["question"], r["options"]), header)

    return QuestionSet("mmlu", rows, prompt, letter_choices)


def _medmcqa_options(df: pd.DataFrame) -> list[tuple]:
    return [tuple(map(str, o)) for o in df[["opa", "opb", "opc", "opd"]].to_numpy()]


def medmcqa_set() -> QuestionSet:
    val = _parquet("medmcqa", "data/validation-*.parquet")
    train = _parquet("medmcqa", "data/train-*.parquet")
    rows = pd.DataFrame({
        "question_id": val.id.astype(str),
        "subject": val.subject_name.astype(str),
        "topic": val.topic_name.fillna("").astype(str),
        "question": val.question.astype(str).str.strip(),
        "options": _medmcqa_options(val),
        "answer": val.cop.astype(int),
        "context": "",
    })
    pool = train[(train.subject_name != "Dental") & train.cop.between(0, 3)].head(N_SHOTS)
    shots = [qa_text(str(q).strip(), o) + " " + LETTERS[int(a)]
             for q, o, a in zip(pool.question, _medmcqa_options(pool), pool.cop, strict=True)]
    return QuestionSet("medmcqa", rows,
                       lambda r: with_shots(shots, qa_text(r["question"], r["options"])),
                       letter_choices)


def medqa_set() -> QuestionSet:
    def read(split: str) -> pd.DataFrame:
        df = pd.concat([pd.read_json(f, lines=True) for f in _files("medqa", f"{split}.json")],
                       ignore_index=True)
        question = (df.sent1.astype(str) + " " + df.sent2.fillna("").astype(str)).str.strip()
        return pd.DataFrame({
            "question_id": df.id.astype(str),
            "subject": "usmle",
            "topic": "",
            "question": question,
            "options": [tuple(map(str, o)) for o in df[[f"ending{i}" for i in range(4)]]
                        .to_numpy()],
            "answer": df.label.astype(int),
            "context": "",
        })

    rows, dev = read("test"), read("dev")
    shots = [qa_text(q, o) + " " + LETTERS[a]
             for q, o, a in zip(dev.question[:N_SHOTS], dev.options[:N_SHOTS],
                                dev.answer[:N_SHOTS], strict=True)]
    return QuestionSet("medqa", rows,
                       lambda r: with_shots(shots, qa_text(r["question"], r["options"])),
                       letter_choices)


PUBMEDQA_WORDS = ("yes", "no", "maybe")


def pubmedqa_set() -> QuestionSet:
    df = _parquet("pubmedqa", "pqa_labeled/train-*.parquet")
    rows = pd.DataFrame({
        "question_id": df.pubid.astype(str),
        "subject": "pubmedqa",
        "topic": "",
        "question": df.question.astype(str),
        "options": [PUBMEDQA_WORDS] * len(df),
        "answer": [PUBMEDQA_WORDS.index(d) for d in df.final_decision],
        "context": [" ".join(c["contexts"]) for c in df.context],
    })
    return QuestionSet("pubmedqa", rows,
                       lambda r: f"Abstract: {r['context']}\nQuestion: {r['question']}\nAnswer:",
                       lambda r: [f" {w}" for w in r["options"]])


LOADERS = {"mmlu_pro": mmlu_pro_set, "mmlu": mmlu_set, "medmcqa": medmcqa_set,
           "medqa": medqa_set, "pubmedqa": pubmedqa_set}


def training_prompt(row: dict) -> str:
    """The fine-tunes' training prompt (cabench.finetune.medmcqa_rows), after any abstract."""
    lead = f"{row['context']}\n" if row["context"] else ""
    return f"{lead}{str(row['question']).strip()}\n"


def training_answer(option) -> str:
    """An option as the training text names it (cabench.finetune.medmcqa_rows)."""
    return str(option).strip().rstrip(".").strip()


def _ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False).input_ids)


def encode_exam(tokenizer, context: str, choices: list[str]) -> tuple[list[int], list[list[int]]]:
    """lm-eval's encoding of each (context, choice) pair: trailing spaces of the context move to
    the choice, the context is tokenised alone and the choice is the rest of the pair's tokens.
    """
    n = len(context) - len(context.rstrip())
    if n:
        choices, context = [context[-n:] + c for c in choices], context[:-n]
    ctx = _ids(tokenizer, context)
    return ctx, [_ids(tokenizer, context + c)[len(ctx):] for c in choices]


def encode_training(tokenizer, row: dict) -> tuple[list[int], list[list[int]], list[int]]:
    """(context, continuation per option, characters per continuation) in the training format.

    Training tokenised the prompt and "The correct answer is <answer>. <explanation>" apart
    (cabench.finetune.encode_all), after a BOS token if the tokenizer uses one. The context
    ends with the tokens of "The correct answer is", and each continuation is the rest of
    "The correct answer is <option>.".
    """
    head = _ids(tokenizer, ANSWER)
    context = _bos(tokenizer) + _ids(tokenizer, training_prompt(row)) + head
    continuations, chars = [], []
    for option in row["options"]:
        text = f" {training_answer(option)}."
        whole = _ids(tokenizer, ANSWER + text)
        if whole[:len(head)] != head:
            raise ValueError(f"{ANSWER!r} tokenises differently before {text!r}")
        continuations.append(whole[len(head):])
        chars.append(len(text))
    return context, continuations, chars


class PrefixReuse:
    """Last-position logits for token sequences, reusing the computation of the tokens each one
    shares with the one before (the worked examples). Sharing fewer than `min_shared` tokens
    starts afresh."""

    def __init__(self, model, device, min_shared: int = 16):
        self.model, self.device, self.min_shared = model, device, min_shared
        self.ids: list[int] = []
        self.cache = None

    def shared(self, ids) -> int:
        """Tokens at the start of `ids` already in the cache, leaving at least one to run."""
        n = min(len(self.ids), len(ids) - 1)
        if self.cache is None or n <= 0:
            return 0
        differ = np.flatnonzero(np.asarray(self.ids[:n]) != np.asarray(ids[:n]))
        return int(differ[0]) if differ.size else n

    def last_logits(self, ids):
        import torch

        shared = self.shared(ids)
        if shared < self.min_shared:
            self.cache, shared = None, 0
        else:  # transformers 5 crops by a negative count: the tokens to drop from the end
            self.cache.crop(shared - len(self.ids))
        out = self.model(input_ids=torch.tensor([list(ids[shared:])], device=self.device),
                         past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.cache, self.ids = out.past_key_values, list(ids)
        return out.logits[0, -1].float()


def score_choices(model, context: list[int], continuations: list[list[int]], device) -> np.ndarray:
    """Total log-likelihood of each continuation after the context, in one right-padded batch.

    Only the positions that predict continuation tokens get logits: from the context's last
    token to the end of the longest continuation.
    """
    import torch

    seqs = [context + c for c in continuations]
    width = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), width), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    keep = width - len(context) + 1
    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                   logits_to_keep=keep).logits.float()
    logp = torch.log_softmax(logits, dim=-1)
    return np.array([float(logp[i, torch.arange(len(c)), torch.tensor(c)].sum())
                     for i, c in enumerate(continuations)])


def _progress(done: int, total: int, start: float, every: int | None, what: str) -> None:
    import time

    if every and (done % every == 0 or done == total):
        elapsed = time.time() - start
        print(f"{what}: {done}/{total} questions, {elapsed:.0f} s, {elapsed / done:.3f} s each",
              flush=True)


def evaluate_exam(model, tokenizer, qs: QuestionSet, rows: pd.DataFrame, device,
                  log_every: int | None = None, check_reuse: int = 0) -> tuple[pd.DataFrame, dict]:
    """Each question's option log-likelihoods and answer in the exam format.

    With check_reuse > 0, the first that many single-token questions are also run without
    PrefixReuse; the summary gives the largest difference in an option's log-likelihood and how
    many answers agree.
    """
    import time

    import torch

    reuse, out, diffs, agree = PrefixReuse(model, device), [], [], 0
    start = time.time()
    with torch.no_grad():
        for i, r in enumerate(rows.to_dict("records"), 1):
            ctx, conts = encode_exam(tokenizer, qs.exam_prompt(r), qs.exam_choices(r))
            if all(len(c) == 1 for c in conts):
                tokens = [c[0] for c in conts]
                ll = torch.log_softmax(reuse.last_logits(ctx), -1)[tokens].cpu().numpy()
                if len(diffs) < check_reuse:
                    full = model(input_ids=torch.tensor([ctx], device=device),
                                 logits_to_keep=1).logits[0, -1].float()
                    full = torch.log_softmax(full, -1)[tokens].cpu().numpy()
                    diffs.append(float(np.abs(full - ll).max()))
                    agree += int(full.argmax() == ll.argmax())
            else:
                ll = score_choices(model, ctx, conts, device)
            out.append((r["question_id"], r["subject"], r["topic"], r["answer"],
                        int(ll.argmax()), [float(x) for x in ll]))
            _progress(i, len(rows), start, log_every, f"{qs.name} exam")
    df = pd.DataFrame(out, columns=["question_id", "subject", "topic", "answer", "pred", "ll"])
    df["correct"] = df.pred == df.answer
    check = ({"reuse_checked": len(diffs), "reuse_max_diff": max(diffs),
              "reuse_same_answer": agree} if diffs else {})
    return df, check


def evaluate_training(model, tokenizer, name: str, rows: pd.DataFrame, device,
                      log_every: int | None = None) -> pd.DataFrame:
    """Each question's option log-likelihoods and answer in the training format. `pred` takes
    the highest log-likelihood per character, `pred_total` the highest total."""
    import time

    import torch

    out, start = [], time.time()
    with torch.no_grad():
        for i, r in enumerate(rows.to_dict("records"), 1):
            ctx, conts, chars = encode_training(tokenizer, r)
            ll = score_choices(model, ctx, conts, device)
            out.append((r["question_id"], r["subject"], r["topic"], r["answer"],
                        int((ll / np.array(chars)).argmax()), int(ll.argmax()),
                        [float(x) for x in ll], chars))
            _progress(i, len(rows), start, log_every, f"{name} training")
    df = pd.DataFrame(out, columns=["question_id", "subject", "topic", "answer", "pred",
                                    "pred_total", "ll", "chars"])
    df["correct"] = df.pred == df.answer
    df["correct_total"] = df.pred_total == df.answer
    return df


_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def clean_number(text: str) -> str:
    return text.replace("$", "").replace(",", "").rstrip(".")


def gsm8k_target(solution: str) -> str:
    """The final answer of a GSM8K solution, after "####"."""
    return clean_number(solution.split("####")[-1].strip())


def gsm8k_answer(reply: str) -> tuple[str | None, str]:
    """(answer, rule): the number after "####", else after "The answer is" (the maths
    fine-tune's training text states its answer first), else the last number."""
    for rule, pattern in (("####", rf"####\s*({_NUMBER})"),
                          ("stated", rf"(?i)the (?:correct |final )?answer is:?\s*({_NUMBER})")):
        m = re.search(pattern, reply)
        if m:
            return clean_number(m.group(1)), rule
    numbers = re.findall(_NUMBER, reply)
    return (clean_number(numbers[-1]), "last number") if numbers else (None, "none")


def same_number(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def gsm8k_questions() -> tuple[pd.DataFrame, str]:
    """(scored questions with their target, the five worked examples as one block of text)."""
    df = _parquet("gsm8k", "main/test-*.parquet")
    shots = "\n\n".join(f"Question: {q}\nAnswer: {a}"
                        for q, a in zip(df.question[:N_SHOTS], df.answer[:N_SHOTS], strict=True))
    rest = df.iloc[N_SHOTS:]
    return pd.DataFrame({"question_id": rest.index.astype(str).to_numpy(),
                         "question": rest.question.to_numpy(),
                         "target": [gsm8k_target(a) for a in rest.answer]}), shots


def cut_reply(text: str) -> str:
    """A generated answer up to the next question or blank line."""
    for stop in ("Question:", "\n\n"):
        text = text.split(stop)[0]
    return text.strip()


def evaluate_gsm8k(model, tokenizer, rows: pd.DataFrame, shots: str, device,
                   batch_size: int = 64, max_new_tokens: int = 256,
                   log_every: int | None = None) -> pd.DataFrame:
    """Greedy worked answers of up to 256 tokens (lm-eval's gsm8k limit), shortest prompts
    first, and whether each final number is right."""
    import time

    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = [f"{shots}\n\nQuestion: {q}\nAnswer:" for q in rows.question]
    order = np.argsort([len(p) for p in prompts], kind="stable")
    replies, start = [""] * len(prompts), time.time()
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 stop_strings=["Question:", "\n\n"], tokenizer=tokenizer,
                                 pad_token_id=tokenizer.pad_token_id)
            texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                           skip_special_tokens=True)
            for i, t in zip(idx, texts, strict=True):
                replies[i] = cut_reply(t)
            _progress(min(b + batch_size, len(order)), len(order), start, log_every,
                      "gsm8k generate")
    found = [gsm8k_answer(r) for r in replies]
    df = pd.DataFrame({"question_id": rows.question_id.to_numpy(),
                       "subject": "gsm8k", "topic": "",
                       "target": rows.target.to_numpy(), "reply": replies,
                       "extracted": [f[0] for f in found], "rule": [f[1] for f in found]})
    df["correct"] = [same_number(a, t) for a, t in zip(df.extracted, df.target, strict=True)]
    return df
