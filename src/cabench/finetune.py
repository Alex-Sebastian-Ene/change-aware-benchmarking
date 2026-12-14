"""Fine-tune every weight of a base model on one subject's questions and answers, saving
checkpoints along the run as separately tracked models (forgetting study, owner S. Ene).

Training text is plain sentences: the question, then "The correct answer is <answer text>."
and any explanation. It never shows lettered options or the "Answer:" cue of the pinned
MMLU-Pro prompt, so a run teaches the subject, not the exam's answer format. The loss covers
the answer and explanation only.

Weights train in float32 with bfloat16 compute on the GPU: AdamW, a linear warm-up, then
cosine decay. A model whose weights, gradients and AdamW state don't fit on one GPU has its
layers split across several (`split_across`), which changes where it computes but not what.
Each checkpoint is saved in the base model's dtypes, shard files and tensor
names (cabench.ablation.write_weights), so it loads like the base and the pinned harness can
evaluate it as a local checkpoint. Its lineage row names its parent: the base model for the
first checkpoint, the previous checkpoint after that.

Models too large to train every weight of (about 16 bytes of state per parameter, so 14B is
the ceiling on our GPUs) train LoRA adapters instead (`method: lora`, or `qlora` with the
frozen base held in 4 bits). The base stays frozen; each checkpoint saves only the adapter,
with the base it belongs to (`write_adapter`), and scoring merges it into the base's own
bfloat16 weights, so a parent and its child are scored the same way. These children are a
different kind of change from the full-weight runs and are labelled by their method.

A run can be continued after its job stops (a time limit or pre-emption): `save_state`
writes the trainable weights, the optimizer state and the progress so far, and `train`
picks up from the step after. The data order is fixed by the seed, so a continued run sees
the same examples in the same order; on a GPU it is not bit-identical to an unbroken run,
as no two GPU runs are.

Datasets come in through adapters that turn a source table into rows of id, subject,
question, options, prompt and target. Before training, items that copy an MMLU-Pro test
question are dropped (`overlapping`).
"""

import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

ANSWER = "The correct answer is"
METHODS = ("full", "lora", "qlora")
# Every linear layer of a Qwen2/Llama-style block, as in the QLoRA paper.
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FT_LINEAGE_COLUMNS = (
    "variant", "model_repo", "model_id", "path", "parent_repo", "parent_id", "base_repo",
    "base_sha", "step", "examples_seen", "subject", "dataset", "dataset_sha", "seed",
    "recipe", "method", "val_loss", "created_utc",
)

# "Ans. is 'b' i.e., ", "Ans: c ", "Ans. (b) ": an explanation's opening reference to an
# option letter, which the training text never shows. A lower-case letter must not run into
# a lower-case word ("Ans. acute ..."), an upper-case one not into any letter.
_ANS_PREFIX = re.compile(
    r"""^(?i:ans(?:wer)?)[\s.:\-]*(?i:is\b)?[\s.:\-]*[(\['"`\u2018\u2019]?\s*"""
    r"""(?:[a-d](?![a-z])|[A-D](?![A-Za-z]))\s*[)\]'"`\u2018\u2019]?[\s.:,\-]*(?:(?i:i\.?\s?e\.?),?\s*)?"""
)


def clean_explanation(text) -> str:
    """One-line explanation without an opening "Ans. is 'b' i.e.," reference."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return _ANS_PREFIX.sub("", text, count=1).strip()


def medmcqa_rows(df: pd.DataFrame) -> pd.DataFrame:
    """MedMCQA as training rows: the question, then the correct option's text and the
    explanation."""
    options = df[["opa", "opb", "opc", "opd"]].astype(str).to_numpy()
    cop = df.cop.astype(int).to_numpy()
    if ((cop < 0) | (cop > 3)).any():
        raise ValueError("MedMCQA rows without a correct option (cop outside 0-3)")
    answers = [a.strip().rstrip(".").strip() for a in options[np.arange(len(df)), cop]]
    explanations = [clean_explanation(e) for e in df.exp]
    questions = df.question.astype(str).str.strip()
    ids = df.id.astype(str).to_numpy()
    return pd.DataFrame({
        "id": ids,
        "group": ids,
        "subject": df.subject_name.astype(str).to_numpy(),
        "question": questions.to_numpy(),
        "options": [list(o) for o in options],
        "prompt": (questions + "\n").to_numpy(),
        "target": [f"{ANSWER} {a}." + (f" {e}" if e else "")
                   for a, e in zip(answers, explanations, strict=True)],
    })


# The last "The answer is" with nothing but its answer after it, on a line of its own or run
# on from the solution's final sentence ("...$\boxed{14}$.The answer is: 14").
_FINAL_ANSWER = re.compile(r"The answer is:?\s*([^\n]+?)\s*$")


def metamathqa_rows(df: pd.DataFrame) -> pd.DataFrame:
    """MetaMathQA as training rows: the problem, then its final answer and the worked
    solution. Rewrites of one original problem share a group, so a validation hold-out can
    keep them together. Rows without a final "The answer is" line are dropped."""
    rows = []
    for i, (query, response, kind, original) in enumerate(zip(
            df["query"], df.response, df.type, df.original_question, strict=True)):
        response = str(response).rstrip()
        m = _FINAL_ANSWER.search(response)
        if not m:
            continue
        answer = m.group(1).strip().rstrip(".").strip()
        solution = response[:m.start()].strip()
        question = str(query).strip()
        rows.append((f"metamathqa-{i}", str(original).strip(), str(kind), question, [],
                     question + "\n", f"{ANSWER} {answer}." + (f" {solution}" if solution else "")))
    return pd.DataFrame(rows, columns=["id", "group", "subject", "question", "options",
                                       "prompt", "target"])


def hold_out(rows: pd.DataFrame, n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split whole random groups off until at least n rows are held out: (rest, held out)."""
    groups = rows.group.drop_duplicates().sample(frac=1, random_state=seed)
    sizes = rows.groupby("group").size().loc[groups.to_numpy()].cumsum()
    chosen = set(sizes.index[:int(np.searchsorted(sizes.to_numpy(), n)) + 1])
    held = rows.group.isin(chosen)
    return rows[~held], rows[held]


@dataclass(frozen=True)
class Adapter:
    rows: Callable[[pd.DataFrame], pd.DataFrame]
    splits: dict  # split name -> glob of its files inside the dataset repository


ADAPTERS = {
    "medmcqa": Adapter(medmcqa_rows, {"train": "data/train-*.parquet",
                                      "validation": "data/validation-*.parquet"}),
    "metamathqa": Adapter(metamathqa_rows, {"train": "MetaMathQA-395K.json"}),
}


def read_table(path) -> pd.DataFrame:
    """A parquet, JSON (one array of records) or JSON Lines file as a table."""
    name = str(path)
    if name.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    if name.endswith(".json"):
        return pd.read_json(path, orient="records")
    return pd.read_parquet(path)


def load_source(repo: str, sha: str, adapter: Adapter) -> dict:
    """Split name -> training rows, read from the pinned dataset revision."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo, repo_type="dataset", revision=sha,
                                  allow_patterns=list(adapter.splits.values())))
    out = {}
    for split, pattern in adapter.splits.items():
        files = sorted(root.glob(pattern))
        if not files:
            raise FileNotFoundError(f"no {pattern} in {repo}@{sha}")
        out[split] = adapter.rows(pd.concat([read_table(f) for f in files], ignore_index=True))
    return out


def words(text) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()


def overlapping(items: pd.DataFrame, test: pd.DataFrame, n: int = 13, share: float = 0.5,
                same_words: float = 0.5, same_options: int = 3) -> pd.DataFrame:
    """Training items that copy a test question, as rows of id, question_id and reason.

    items has id, question and options; test has question_id, question and options (the
    MMLU-Pro test set). An item is a copy when either
    - "wording": at least `share` of its question's n-word sequences occur in one test question;
    - "stem and options": its question and a test question share at least `same_words` of
      their words (Jaccard, after normalising) and at least `same_options` of its options are
      that question's options.
    Shared options alone are not enough. MMLU-Pro gives each question ten options, so stock
    lists (vitamins, brain lobes, bacteria) recur across unrelated questions.
    Each item names one test question: the best match, and among equal matches the smallest
    question_id (as text), so the result doesn't depend on the run's hash order. An item that
    copies several test questions therefore names only one of them; to find every test
    question that copies an item, pass the test questions as the items.
    """
    def key(text) -> str:
        return " ".join(words(text))

    def best_first(hits: Counter) -> list:
        return sorted(hits.items(), key=lambda qc: (-qc[1], str(qc[0])))

    grams, options, stems = defaultdict(set), defaultdict(set), {}
    for qid, question, opts in zip(test.question_id, test.question, test.options, strict=True):
        w = words(question)
        for k in range(len(w) - n + 1):
            grams[" ".join(w[k:k + n])].add(qid)
        stems[qid] = set(w)
        for o in opts:
            if key(o):
                options[key(o)].add(qid)

    found = []
    for iid, question, opts in zip(items.id, items.question, items.options, strict=True):
        w = words(question)
        item_grams = {" ".join(w[k:k + n]) for k in range(len(w) - n + 1)}
        hits = Counter(q for g in item_grams for q in grams.get(g, ()))
        if hits:
            qid, count = best_first(hits)[0]
            if count / len(item_grams) >= share:
                found.append((iid, qid, "wording"))
                continue
        mine = set(w)
        hits = Counter(q for k in {key(o) for o in opts} if k for q in options.get(k, ()))
        for qid, count in best_first(hits):
            if count < same_options:
                break
            theirs = stems[qid]
            if mine and len(mine & theirs) / len(mine | theirs) >= same_words:
                found.append((iid, qid, "stem and options"))
                break
    return pd.DataFrame(found, columns=["id", "question_id", "reason"])


@dataclass(frozen=True, eq=False)
class Example:
    input_ids: np.ndarray
    labels: np.ndarray  # -100 where there is no loss: the prompt


def _bos(tokenizer) -> list[int]:
    """The BOS token if the tokenizer starts every text with one (Llama, Gemma); none for Qwen."""
    bos = tokenizer.bos_token_id
    return [bos] if bos is not None and tokenizer("x").input_ids[:1] == [bos] else []


def encode_all(tokenizer, prompts, targets, max_tokens: int,
               chunk: int = 10_000) -> tuple[list, int]:
    """Examples for (prompt, target) pairs, cut to max_tokens, and how many were dropped
    because no answer token fitted. Tokens are kept as int32 arrays and tokenised in chunks,
    so a few hundred thousand examples take little memory."""
    bos = _bos(tokenizer)
    prompts, targets = list(prompts), list(targets)
    examples, dropped = [], 0
    for start in range(0, len(prompts), chunk):
        p_ids = tokenizer(prompts[start:start + chunk], add_special_tokens=False).input_ids
        t_ids = tokenizer(targets[start:start + chunk], add_special_tokens=False).input_ids
        for p, t in zip(p_ids, t_ids, strict=True):
            p, t = bos + p, t + [tokenizer.eos_token_id]
            ids, labels = (p + t)[:max_tokens], ([-100] * len(p) + t)[:max_tokens]
            if all(x == -100 for x in labels[1:]):
                dropped += 1
                continue
            examples.append(Example(np.array(ids, dtype=np.int32),
                                    np.array(labels, dtype=np.int32)))
    return examples, dropped


def plan_steps(n_examples: int, batch_size: int, seed: int) -> list[np.ndarray]:
    """Example indices for each optimizer step: one shuffled pass, whole steps only."""
    order = np.random.default_rng(seed).permutation(n_examples)
    return [order[i * batch_size:(i + 1) * batch_size] for i in range(n_examples // batch_size)]


def micro_batches(examples: list, idx, max_tokens: int, pad_id: int) -> list[tuple]:
    """One step's examples as padded (input_ids, attention_mask, labels) micro-batches of at
    most max_tokens tokens each, padding included, which bounds the GPU memory a forward pass
    needs. Longest first, so similar lengths share a micro-batch and little is padded; the
    order inside a step doesn't change its gradient."""
    import torch

    idx = sorted(idx, key=lambda i: -len(examples[i].input_ids))
    groups, current = [], []
    for i in idx:
        if current and (len(current) + 1) * len(examples[current[0]].input_ids) > max_tokens:
            groups.append(current)
            current = []
        current.append(i)
    groups += [current] if current else []
    out = []
    for group in ([examples[i] for i in g] for g in groups):
        length = len(group[0].input_ids)
        ids = torch.full((len(group), length), pad_id, dtype=torch.long)
        labels = torch.full((len(group), length), -100, dtype=torch.long)
        mask = torch.zeros((len(group), length), dtype=torch.long)
        for r, e in enumerate(group):
            ids[r, :len(e.input_ids)] = torch.as_tensor(e.input_ids)
            labels[r, :len(e.labels)] = torch.as_tensor(e.labels)
            mask[r, :len(e.input_ids)] = 1
        out.append((ids, mask, labels))
    return out


def lr_at(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    """Learning rate for optimizer step `step` (0-based) of `total`: linear warm-up to peak,
    then cosine decay to min_ratio x peak at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - 1 - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


@dataclass(frozen=True)
class Settings:
    seed: int = 0
    batch_size: int = 64  # examples per optimizer step
    micro_batch_tokens: int = 2048  # tokens per forward pass, padding included
    max_tokens: int = 512  # per example
    lr: float = 1e-5
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    validation_examples: int = 1000
    gradient_checkpointing: bool = False
    gpus: int = 1  # GPUs the model's layers are split across (split_across)
    # "full" trains every weight in float32. "lora" freezes the base in bfloat16 and trains
    # LoRA adapters in float32; "qlora" does the same with the frozen base in 4 bits (NF4).
    method: str = "full"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: tuple = LORA_TARGETS

    def __post_init__(self):
        if self.micro_batch_tokens < self.max_tokens:
            raise ValueError("micro_batch_tokens must hold at least one example of max_tokens")
        if self.gpus < 1:
            raise ValueError("gpus must be at least 1")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {self.method!r}")
        if self.method == "qlora" and self.gpus != 1:
            raise ValueError("qlora runs on one GPU: the 4-bit base of a 72B model fits on one")
        if self.method != "full" and (self.lora_rank < 1 or not self.lora_targets):
            raise ValueError("LoRA needs lora_rank >= 1 and at least one target module")

    @classmethod
    def from_config(cls, config: dict) -> "Settings":
        given = dict(config.get("train", {}) or {})
        unknown = set(given) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown train settings: {sorted(unknown)}")
        if "lora_targets" in given:
            given["lora_targets"] = tuple(given["lora_targets"])
        return cls(**given)


def checkpoint_steps(spec, total: int) -> list[int]:
    """Configured checkpoint steps with "end" as the last step; steps past `total` dropped."""
    steps = {total if s == "end" else int(s) for s in spec}
    return sorted(s for s in steps if 0 < s <= total)


def _autocast(device, cache: bool = True):
    import torch

    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda",
                          cache_enabled=cache)


def _inputs_to(device):
    """A forward pre-hook that moves a module's tensor arguments to `device`."""
    import torch

    def move(x):
        if isinstance(x, torch.Tensor):
            return x.to(device)
        if type(x) in (tuple, list):
            return type(x)(move(v) for v in x)
        if type(x) is dict:
            return {k: move(v) for k, v in x.items()}
        return x

    return lambda module, args, kwargs: (move(args), move(kwargs))


def _layer_gpus(model, gpus: int) -> tuple[list[int], int]:
    """split_across's placement: which GPU each layer goes to, and which takes the norm and
    head (the first when the head is tied to the embeddings, else the last). Reads only the
    shapes, so the model may be an empty one on the meta device."""
    inner, head = model.model, model.lm_head
    tied = head.weight is inner.embed_tokens.weight
    sizes = [sum(p.numel() for p in layer.parameters()) for layer in inner.layers]
    first = inner.embed_tokens.weight.numel()
    total = first + sum(sizes) + (0 if tied else head.weight.numel())
    # A layer goes to the GPU whose share of the weights holds the layer's midpoint.
    starts = first + np.cumsum([0, *sizes[:-1]])
    where = [min(gpus - 1, int((s + n / 2) * gpus // total))
             for s, n in zip(starts, sizes, strict=True)]
    return where, 0 if tied else gpus - 1


def device_map(model, gpus: int) -> dict[str, int]:
    """split_across's placement as a from_pretrained device_map, so each layer's weights load
    straight onto its GPU rather than through host memory. `model` may be an empty one on
    the meta device. from_pretrained then adds accelerate's hooks, which move each layer's
    inputs to its GPU as split_across's do."""
    where, last = _layer_gpus(model, gpus)
    first = ["model.embed_tokens"]
    if getattr(model.model, "rotary_emb", None) is not None:
        first.append("model.rotary_emb")
    return {**dict.fromkeys(first, 0), **{f"model.layers.{i}": d for i, d in enumerate(where)},
            "model.norm": last, "lm_head": last}


def split_across(model, devices: list) -> list[int]:
    """Place a decoder-only model (embeddings, a stack of layers, a final norm and an output
    head, as in Qwen2 and Llama) on several GPUs, for a model whose float32 weights,
    gradients and AdamW state don't fit on one. Each GPU gets a run of consecutive layers
    holding an equal share of the weights, the first also the embeddings and the last the
    norm and head (or the first, when the head is tied to the embeddings). Each layer, the
    norm and the head move their inputs to their own GPU as they run, so the model is called
    as usual with its inputs on the first GPU.

    One GPU computes at a time, so the arithmetic is that of one GPU with the combined
    memory: the same steps, micro-batches and optimizer, only slower than data-parallel
    training would be. Returns the number of layers on each GPU.
    """
    inner, head = model.model, model.lm_head
    where, last = _layer_gpus(model, len(devices))
    inner.embed_tokens.to(devices[0])
    if getattr(inner, "rotary_emb", None) is not None:
        inner.rotary_emb.to(devices[0])
    for layer, d in zip(inner.layers, where, strict=True):
        layer.to(devices[d])
    for module in (inner.norm, head):
        module.to(devices[last])
    for module in (*inner.layers, inner.norm, head):
        module.register_forward_pre_hook(_inputs_to(next(module.parameters()).device),
                                         with_kwargs=True)
    stray = [name for name, t in (*model.named_parameters(), *model.named_buffers())
             if t.device not in devices]
    if stray:
        raise ValueError(f"not placed on {devices}: {stray[:3]}")
    return [where.count(d) for d in range(len(devices))]


def place(model, device, gpus: int = 1) -> list[int] | None:
    """Move the model to `device`, or with gpus > 1 split its layers across the first
    `gpus` GPUs (split_across) and return the number of layers on each."""
    import torch

    if gpus == 1:
        model.to(device)
        return None
    if torch.cuda.device_count() < gpus:
        raise SystemExit(f"asked to split the model across {gpus} GPUs, but "
                         f"{torch.cuda.device_count()} are visible")
    return split_across(model, [torch.device("cuda", i) for i in range(gpus)])


def answer_loss(model, ids, mask, labels):
    """Summed cross-entropy over the answer tokens of one micro-batch, and how many there are."""
    import torch.nn.functional as F

    # Under gradient checkpointing, autocast must not keep a bfloat16 copy of every weight
    # until the forward pass ends, which would undo much of what checkpointing saves.
    cache = not getattr(model, "is_gradient_checkpointing", False)
    with _autocast(ids.device, cache):
        logits = model(input_ids=ids, attention_mask=mask).logits
    labels = labels.to(logits.device)  # the last GPU when the layers are split
    sel = labels[:, 1:] != -100
    loss = F.cross_entropy(logits[:, :-1][sel].float(), labels[:, 1:][sel], reduction="sum")
    return loss, int(sel.sum())


def mean_loss(model, examples: list, device, max_tokens: int, pad_id: int) -> float:
    """Mean loss per answer token over a set of examples (validation)."""
    import torch

    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ids, mask, labels in micro_batches(examples, range(len(examples)), max_tokens, pad_id):
            loss, n = answer_loss(model, ids.to(device), mask.to(device), labels.to(device))
            total, count = total + loss.item(), count + n
    model.train(was_training)
    return total / max(count, 1)


def train(model, examples: list, steps: list, settings: Settings, device, pad_id: int,
          total: int | None = None, on_checkpoint=None, checkpoint_at=(), log=print,
          log_every: int = 25, start: int = 0, optimizer_state: dict | None = None,
          on_state=None, state_every: float | None = None,
          deadline: float | None = None) -> list[dict]:
    """Run the optimizer steps; returns one row per step (loss, learning rate, tokens, time).

    `total` is the full run's step count, which sets the learning-rate schedule, so a timing
    run that stops early takes the same first steps as the real one. on_checkpoint(step) is
    called after each step in checkpoint_at. Only parameters that require gradients train
    (all of them for a full run, the adapters for LoRA).

    To continue a run, `start` is the number of steps already taken and `optimizer_state`
    the optimizer's state after them (emptied once loaded); the model must hold the weights
    from that point.
    on_state(step, optimizer, rows) saves what a later run needs to continue, with `rows`
    the steps taken so far in this call: it is called after each checkpoint, every
    `state_every` seconds, and once `deadline` (a time.time() value) has passed, after which
    training stops early. Returned rows cover only the steps taken here, with tokens and
    seconds counted from `start`.

    After the first step, once the optimizer state exists, the largest micro-batch the run
    can meet (its longest examples) is passed forward and back without updating anything,
    so the peak GPU memory, and any shortage, shows within the first minutes. A continued
    run does the same after its first step.
    """
    import torch

    total = total or len(steps)
    lengths = np.array([len(e.input_ids) for e in examples])
    longest = np.argsort(-lengths, kind="stable")[:settings.micro_batch_tokens // lengths.max() + 1]
    probe = micro_batches(examples, longest, settings.micro_batch_tokens, pad_id)[0]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=settings.lr, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=settings.weight_decay, fused=device.type == "cuda")
    if optimizer_state is not None:
        opt.load_state_dict(optimizer_state)
        # Own every loaded tensor and empty the given dict, so a memory-mapped state from
        # load_state is let go: tensors left on the CPU would still map the saved file, which
        # then keeps its disk space after the next save replaces it.
        for state in opt.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and value.device.type == "cpu":
                    state[key] = value.clone()
        optimizer_state.clear()
    checkpoint_at = set(checkpoint_at)
    history, tokens, t0 = [], 0, time.time()
    last_state = t0
    model.train()
    for step, idx in enumerate(steps[start:], start=start + 1):
        lr = lr_at(step - 1, total, settings.lr, settings.warmup_steps, settings.min_lr_ratio)
        for group in opt.param_groups:
            group["lr"] = lr
        micro = micro_batches(examples, idx, settings.micro_batch_tokens, pad_id)
        n_answer = sum(int((labels[:, 1:] != -100).sum()) for _, _, labels in micro)
        step_loss = 0.0
        for ids, mask, labels in micro:
            loss, _ = answer_loss(model, ids.to(device), mask.to(device), labels.to(device))
            (loss / n_answer).backward()
            step_loss += loss.item() / n_answer
            tokens += int(mask.sum())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, settings.grad_clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == start + 1:
            ids, mask, labels = (t.to(device) for t in probe)
            answer_loss(model, ids, mask, labels)[0].backward()
            opt.zero_grad(set_to_none=True)
        seconds = time.time() - t0
        history.append({"step": step, "loss": step_loss, "lr": lr, "grad_norm": grad_norm,
                        "tokens": tokens, "seconds": round(seconds, 2)})
        if step % log_every == 0 or step == len(steps):
            left = seconds / (step - start) * (len(steps) - step)
            log(f"step {step}/{len(steps)}: loss {step_loss:.4f}, lr {lr:.2e}, "
                f"{tokens / seconds:.0f} tokens/s, {seconds / 60:.1f} min, "
                f"about {left / 60:.0f} min left")
        if on_checkpoint and step in checkpoint_at:
            on_checkpoint(step)
            model.train()
        if on_state is not None and step < len(steps):
            now = time.time()
            late = deadline is not None and now >= deadline
            if step in checkpoint_at or late or (state_every and now - last_state >= state_every):
                on_state(step, opt, history)
                last_state = time.time()
                model.train()
            if late:
                log(f"stopping after step {step} of {len(steps)}: the time budget is used; "
                    "continue with --resume")
                break
    return history


def attach_lora(model, settings: Settings):
    """Freeze the model and add LoRA adapters (peft) to the linear layers named in
    `settings.lora_targets`. The adapters train in float32 next to the frozen base; with
    gradient checkpointing the inputs are made to carry gradients, since no frozen weight
    upstream would."""
    from peft import LoraConfig, get_peft_model

    model.requires_grad_(False)
    if getattr(model, "is_gradient_checkpointing", False):
        model.enable_input_require_grads()
    config = LoraConfig(r=settings.lora_rank, lora_alpha=settings.lora_alpha,
                        lora_dropout=settings.lora_dropout,
                        target_modules=list(settings.lora_targets), bias="none",
                        task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def write_adapter(model, base_repo: str, base_sha: str, out_dir, meta: dict) -> dict:
    """Save a LoRA model's adapter as out_dir/model, with out_dir/finetune.json.

    The folder holds adapter_model.safetensors (float32) and adapter_config.json, as peft
    saves them, and base.json naming the base model by repository and commit, so its
    model_id covers both the adapter and the base it belongs to. As with write_weights, the
    folder stays `.partial` until the saved weights have been read back and match.
    """
    import json
    from pathlib import Path

    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    from cabench.ablation import _check_read_back, _finish, _start

    out_dir = Path(out_dir)
    tensors = {name: t.detach().to(device="cpu", dtype=torch.float32).contiguous()
               for name, t in get_peft_model_state_dict(model).items()}
    partial = _start(out_dir)
    model_out = partial / "model"
    model.peft_config["default"].save_pretrained(model_out)
    config_path = model_out / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = base_repo  # not this machine's cache path
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True))
    (model_out / "base.json").write_text(json.dumps({"repo": base_repo, "sha": base_sha}))
    save_file(tensors, model_out / "adapter_model.safetensors", metadata={"format": "pt"})
    _check_read_back(model_out / "adapter_model.safetensors", tensors, out_dir, partial)
    return _finish(partial, out_dir, meta, "finetune.json")


def _state_folders(state_dir) -> tuple:
    """A saved state's folder, and its `.partial` and `.old` companions."""
    from pathlib import Path

    state_dir = Path(state_dir)
    return (state_dir, state_dir.with_name(state_dir.name + ".partial"),
            state_dir.with_name(state_dir.name + ".old"))


def save_state(state_dir, model, optimizer, progress: Callable[[float], dict]) -> None:
    """Save what a run needs to continue into state_dir: the trainable weights at full
    precision, the optimizer state and RNG states (state.pt), and the progress so far
    (state.json). `progress(seconds)` returns the progress, given the seconds this save has
    taken so far; it is called once state.pt is written, so it can count them.

    It writes `<state_dir>.partial` and then swaps it in, so a job killed while saving
    leaves the previous state whole (`load_state` falls back to `<state_dir>.old`). The
    `.old` state is removed only once a newer one is in place: after a job killed between
    the two renames it is the only complete state left.
    """
    import json
    import shutil

    import torch

    started = time.time()
    state_dir, partial, old = _state_folders(state_dir)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    rng = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    weights = {name: p.detach() for name, p in model.named_parameters() if p.requires_grad}
    torch.save({"weights": weights, "optimizer": optimizer.state_dict(), "rng": rng},
               partial / "state.pt")
    (partial / "state.json").write_text(json.dumps(progress(time.time() - started), indent=1))
    if state_dir.exists():
        if old.exists():
            shutil.rmtree(old)
        state_dir.rename(old)
    partial.rename(state_dir)
    if old.exists():
        shutil.rmtree(old)


def load_state(state_dir, model) -> tuple[dict, dict] | None:
    """Load a state saved by `save_state` into `model` (its trainable weights) and return
    (optimizer state, progress), or None when there is none. The weights are memory-mapped
    and copied into place one at a time, so a large state does not need its size in RAM."""
    import json

    import torch

    state_dir, _, old = _state_folders(state_dir)
    for folder in (state_dir, old):
        if (folder / "state.json").exists() and (folder / "state.pt").exists():
            break
    else:
        return None
    saved = torch.load(folder / "state.pt", map_location="cpu", mmap=True, weights_only=True)
    params = dict(model.named_parameters())
    names = {n for n, p in params.items() if p.requires_grad}
    if set(saved["weights"]) != names:
        raise ValueError(f"{folder} holds other weights than this model trains: "
                         f"{len(names - set(saved['weights']))} missing, "
                         f"{len(set(saved['weights']) - names)} extra")
    with torch.no_grad():
        for name, t in saved["weights"].items():
            params[name].copy_(t)
    torch.set_rng_state(saved["rng"]["cpu"])
    if "cuda" in saved["rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
    return saved["optimizer"], json.loads((folder / "state.json").read_text())


def clear_state(state_dir) -> None:
    """Delete a finished run's saved state, with any `.partial` or `.old` copy a killed save
    left behind."""
    import shutil

    for folder in _state_folders(state_dir):
        if folder.exists():
            shutil.rmtree(folder)


def checkpoint_tensors(model, specs: dict) -> dict:
    """The model's weights under the base model's names, in its dtypes, on the CPU."""
    import torch

    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    state = model.state_dict()
    missing = set(specs) - set(state)
    if missing:
        raise KeyError(f"{len(missing)} base weights not in the model, e.g. {sorted(missing)[:3]}")
    return {name: state[name].detach().to(device="cpu", dtype=dtypes[dtype]).contiguous()
            for name, (dtype, _) in specs.items()}
