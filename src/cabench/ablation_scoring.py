"""Score heads and neurons by how much MMLU-Pro answers depend on them, and measure accuracy
with units zeroed. Runs on the targeting questions only, never on the ones used to measure
change (configs/ablation/mmlu_pro_targeting.csv).

Prompts copy the pinned task configs/tasks/leaderboard_mmlu_pro: the first five validation
questions with their answers as examples, then the question, its lettered options and
"Answer:". Each option is the letter after a space, one token, scored by log-likelihood as
lm-eval does; the answer is the option with the highest one (the `acc` metric).
scripts/ablation/check_prompts.py compares these prompts with a logged evaluation.

A unit's attribution is minus (activation . gradient) of the cross-entropy over the
options, summed over positions: the first-order estimate of how much that loss rises when
the unit is zeroed (Nanda's attribution patching). The activations are the inputs to o_proj
(one slice per head) and down_proj (one entry per neuron).
"""

import string
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cabench.ablation import UNITS, Layout, param_name, unit_columns
from cabench.finetune import device_map

TARGETING_CSV = "configs/ablation/mmlu_pro_targeting.csv"  # relative to the repository root
MMLU_PRO_REPO = "TIGER-Lab/MMLU-Pro"
MMLU_PRO_SHA = "510f79e14b00e56dc7d226e6c80279aaca699ad3"  # as in the pinned task
N_FEWSHOT = 5
FEWSHOT_DELIMITER = "\n\n"
TARGET_DELIMITER = " "
LETTERS = string.ascii_uppercase


def doc_to_text(doc: dict) -> str:
    """configs/tasks/leaderboard_mmlu_pro/utils.py doc_to_text."""
    text = f"{doc['question']}\n"
    for i, option in enumerate(doc["options"]):
        text += f"{LETTERS[i]}. {option}\n"
    return text + "Answer:"


def build_context(doc: dict, fewshot: list[dict]) -> str:
    """lm-eval's few-shot context for the task: first_n sampler, default delimiters."""
    shots = [doc_to_text(d) + TARGET_DELIMITER + d["answer"] for d in fewshot[:N_FEWSHOT]]
    return FEWSHOT_DELIMITER.join(shots + [doc_to_text(doc)])


def load_mmlu_pro(split: str) -> pd.DataFrame:
    """The pinned MMLU-Pro split, read from its parquet file (Hugging Face cache when offline).

    Reads the file directly rather than through `datasets`, which needs Python's bz2 module
    (missing from Iridis's python/3.12.6). Same rows, in the same order.
    """
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(MMLU_PRO_REPO, repo_type="dataset", revision=MMLU_PRO_SHA,
                                  allow_patterns=[f"data/{split}-*.parquet"]))
    files = sorted(root.glob(f"data/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no MMLU-Pro {split} parquet in {root}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def targeting_docs(targeting_csv, limit: int | None = None, seed: int = 0) -> pd.DataFrame:
    """MMLU-Pro test questions listed in the targeting table; `limit` takes a random subset."""
    ids = pd.read_csv(targeting_csv).question_id
    docs = load_mmlu_pro("test")
    docs = docs[docs.question_id.isin(set(ids))]
    if limit is not None and limit < len(docs):
        docs = docs.sample(n=limit, random_state=seed)
    return docs.sort_values("question_id").reset_index(drop=True)


@dataclass(frozen=True)
class Question:
    question_id: int
    category: str
    input_ids: tuple[int, ...]
    option_ids: tuple[int, ...]  # one token per option
    answer: int


def encode_pair(tokenizer, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """lm-eval HFLM._encode_pair: trailing spaces move to the continuation, no special tokens."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tokenizer(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tokenizer(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


def prepare_questions(tokenizer, docs: pd.DataFrame, fewshot: list[dict]) -> list[Question]:
    """Tokenise each question; every option must add exactly one token after the context."""
    out = []
    for doc in docs.to_dict("records"):
        context = build_context(doc, fewshot)
        option_ids, ctx_ids = [], None
        for letter in LETTERS[: len(doc["options"])]:
            ctx, cont = encode_pair(tokenizer, context, TARGET_DELIMITER + letter)
            if len(cont) != 1 or (ctx_ids is not None and ctx != ctx_ids):
                raise ValueError(f"question {doc['question_id']}: option {letter} is not one token")
            ctx_ids = ctx
            option_ids.append(cont[0])
        out.append(Question(int(doc["question_id"]), doc["category"], tuple(ctx_ids),
                            tuple(option_ids), int(doc["answer_index"])))
    return out


def is_adapter(model_dir) -> bool:
    """Whether a model folder holds a LoRA adapter (cabench.finetune.write_adapter)."""
    return (Path(model_dir) / "adapter_config.json").exists()


def model_files_dir(model_dir) -> Path:
    """The folder with a model's config and tokenizer: its own, or its base's for an adapter."""
    import json

    from cabench.ablation import base_snapshot

    model_dir = Path(model_dir)
    if not is_adapter(model_dir):
        return model_dir
    base = json.loads((model_dir / "base.json").read_text())
    return base_snapshot(base["repo"], base["sha"])


def load_model(model_dir, device: str, dtype: str = "bfloat16", gpus: int = 1):
    """A causal LM in eval mode with its weights frozen (gradients flow to activations only).

    For an adapter folder, the base model named in its base.json is loaded and the adapter
    merged into it, so the result is an ordinary model in `dtype`, as the base would be.
    With gpus > 1 the layers are split across that many GPUs as cabench.finetune.split_across
    splits them, and inputs go to the first. The weights load straight onto their device,
    so a 145 GB model needs no 145 GB of host memory.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    files = model_files_dir(model_dir)
    where = device
    if gpus > 1:
        with torch.device("meta"):
            empty = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(files))
        where = device_map(empty, gpus)
    model = AutoModelForCausalLM.from_pretrained(files, dtype=getattr(torch, dtype),
                                                 device_map=where)
    if is_adapter(model_dir):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_dir).merge_and_unload()
    model.eval()
    model.requires_grad_(False)
    return model


def _option_logits(model, q: Question, device, **inputs):
    import torch

    if "inputs_embeds" not in inputs:
        inputs["input_ids"] = torch.tensor([q.input_ids], device=device)
    logits = model(**inputs, logits_to_keep=1).logits[0, -1]
    return logits[list(q.option_ids)].float()


def peak_rss_gib() -> float | None:
    """Peak resident memory of this process in GiB, the unit of sbatch --mem (Linux only).

    Exact, unlike Slurm's MaxRSS, which samples every 30 s and misses short spikes.
    """
    try:
        import resource
    except ImportError:  # Windows
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)  # KiB -> GiB


def _progress(done: int, total: int, start: float, every: int | None, what: str) -> None:
    if every and (done % every == 0 or done == total):
        elapsed = time.time() - start
        print(f"{what}: {done}/{total} questions, {elapsed:.0f} s, {elapsed / done:.3f} s each",
              flush=True)


def answers(model, questions: list[Question], device, log_every: int | None = None) -> pd.DataFrame:
    """The option each question gets (highest log-likelihood) and whether it is right."""
    import torch

    rows, start = [], time.time()
    with torch.no_grad():
        for i, q in enumerate(questions, 1):
            pred = int(_option_logits(model, q, device).argmax())
            rows.append((q.question_id, q.category, pred, pred == q.answer))
            _progress(i, len(questions), start, log_every, "answers")
    return pd.DataFrame(rows, columns=["question_id", "category", "pred", "correct"])


def attribution(model, questions: list[Question], layout: Layout, device,
                units=UNITS, log_every: int | None = None) -> pd.DataFrame:
    """Mean attribution of every unit per category: one row per (unit, unit_id, category)."""
    import torch
    import torch.nn.functional as F

    modules = {u: [model.get_submodule(param_name(u, layer).removesuffix(".weight"))
                   for layer in range(layout.layers)] for u in units}
    captured = {u: [] for u in units}
    hooks = [m.register_forward_pre_hook(lambda mod, args, u=u: captured[u].append(args[0]))
             for u in units for m in modules[u]]
    sums, counts = {}, {}
    embed = model.get_input_embeddings()
    start = time.time()
    try:
        for done, q in enumerate(questions, 1):
            for u in units:
                captured[u].clear()
            ids = torch.tensor([q.input_ids], device=device)
            with torch.enable_grad():
                embeds = embed(ids).detach().requires_grad_(True)
                logits = _option_logits(model, q, device, inputs_embeds=embeds)
                loss = F.cross_entropy(logits[None], torch.tensor([q.answer], device=device))
                acts = [a for u in units for a in captured[u]]
                grads = torch.autograd.grad(loss, acts)
            per_unit, i = {}, 0
            for u in units:
                rows = []
                for a, g in zip(captured[u], grads[i : i + layout.layers], strict=True):
                    prod = (a.detach().float() * g.float())[0].sum(0)  # sum over positions
                    if u == "head":
                        prod = prod.view(layout.heads, layout.head_dim).sum(1)
                    rows.append(-prod)
                i += layout.layers
                per_unit[u] = torch.stack(rows).flatten().cpu().numpy().astype(np.float64)
            for u, v in per_unit.items():
                key = (u, q.category)
                sums[key] = sums.get(key, 0) + v
                counts[key] = counts.get(key, 0) + 1
            _progress(done, len(questions), start, log_every, "attribution")
    finally:
        for h in hooks:
            h.remove()
    frames = []
    for (u, category), total in sums.items():
        layer, index = layout.locate(u, np.arange(layout.total(u)))
        frames.append(pd.DataFrame({
            "unit": u, "unit_id": np.arange(layout.total(u)), "layer": layer, "index": index,
            "category": category, "attribution": total / counts[(u, category)],
            "n_questions": counts[(u, category)],
        }))
    return pd.concat(frames, ignore_index=True)


def shared_prefix(questions: list[Question]) -> int:
    """Tokens every question's prompt starts with (the worked examples), leaving each at least
    one token of its own."""
    first = np.asarray(questions[0].input_ids)
    shared = len(first)
    for q in questions[1:]:
        ids = np.asarray(q.input_ids)
        n = min(shared, len(ids))
        diff = np.flatnonzero(first[:n] != ids[:n])
        shared = int(diff[0]) if diff.size else n
    return min(shared, min(len(q.input_ids) for q in questions) - 1)


def neuron_activity(model, questions: list[Question], layout: Layout, device, shared: int = 0,
                    log_every: int | None = None) -> pd.DataFrame:
    """How strongly each MLP neuron writes on each category's questions: one row per
    (unit_id, category) with `activity`, the mean over the category's questions of the size of
    the neuron's output (|activation| times the norm of its down_proj column), averaged over
    the question's own tokens (from position `shared`, after the worked examples that every
    question starts with). Unlike `attribution`, it does not depend on the answer's gradient,
    and it measures what a question uses, not how the loss would move."""
    import torch

    downs = [model.get_submodule(param_name("neuron", layer).removesuffix(".weight"))
             for layer in range(layout.layers)]
    norms = [d.weight.detach().float().norm(dim=0) for d in downs]
    current = [None] * layout.layers

    def keep(layer, args):
        current[layer] = args[0][0, shared:].detach().float().abs().mean(0) * norms[layer]

    hooks = [d.register_forward_pre_hook(lambda mod, args, layer=layer: keep(layer, args))
             for layer, d in enumerate(downs)]
    sums, counts = {}, {}
    start = time.time()
    try:
        with torch.no_grad():
            for done, q in enumerate(questions, 1):
                model.model(input_ids=torch.tensor([q.input_ids], device=device))
                v = torch.cat(current).cpu().numpy().astype(np.float64)
                sums[q.category] = sums.get(q.category, 0) + v
                counts[q.category] = counts.get(q.category, 0) + 1
                _progress(done, len(questions), start, log_every, "activity")
    finally:
        for h in hooks:
            h.remove()
    ids = np.arange(layout.total("neuron"))
    layer, index = layout.locate("neuron", ids)
    return pd.concat([pd.DataFrame({
        "unit": "neuron", "unit_id": ids, "layer": layer, "index": index, "category": c,
        "activity": total / counts[c], "n_questions": counts[c]})
        for c, total in sums.items()], ignore_index=True)


@contextmanager
def ablated(model, layout: Layout, unit: str, unit_ids):
    """Zero the units in the loaded model for the duration of the block, then restore them."""
    import torch

    layers, index = layout.locate(unit, unit_ids)
    saved = []
    with torch.no_grad():
        for layer in np.unique(layers):
            w = model.get_parameter(param_name(unit, int(layer)))
            cols = torch.as_tensor(unit_columns(layout, unit, index[layers == layer]),
                                   device=w.device)
            saved.append((w, cols, w[:, cols].clone()))
            w[:, cols] = 0
    try:
        yield
    finally:
        with torch.no_grad():
            for w, cols, values in saved:
                w[:, cols] = values
