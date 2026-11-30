"""Ablation test bed for change detection (forgetting study, owner S. Ene).

Ladders of nested ablations of a base model, scored question by question on MMLU-Pro and
MMLU, so that a change detector (IRT, MBAT) can be checked against each step's true change.

A ladder damages the base model one way at increasing doses. Each stage contains the previous
stage's damage, like the checkpoints of a run, so a detector can be asked about the change
from the base model and from the stage before. Kinds of ladder:
- random_neuron, random_head: MLP neurons or attention heads in a random order (one seed);
- targeted_neuron: neurons ranked by how much more their attribution is for one MMLU-Pro
  subject than for any other subject, leaving out the few that matter most for every subject
  (specific_scores), from all layers or one half of them;
- band_neuron: random neurons from the early, middle or late third of the layers only;
- noise: Gaussian noise along one seeded direction, added to every attention and MLP weight
  matrix and scaled to each matrix's standard deviation; the dose is that scale.
A unit dose is a fraction of all units of that type, so ladders of different kinds compare.

A variant is stored as its recipe, never as weights. Editor builds any stage inside a loaded
model and puts the model back afterwards, and the recipe (with, for a targeted ladder, the
ranking file its units were chosen from) is enough to write a variant out as a model
(cabench.ablation.write_weights).

BatchedScorer asks multiple-choice questions in batches: a group's shared worked examples run
once per model, then batches of the questions' own tokens after them. Every model of one base
is asked in exactly the same batches, so their answers differ only through their weights.
"""

import copy
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from cabench.ablation import (
    Layout,
    n_units,
    param_name,
    score_order,
    target_scores,
    unit_columns,
)
from cabench.evaluation import encode_exam

KINDS = ("random_neuron", "random_head", "targeted_neuron", "band_neuron", "noise")
SPANS = {"all": (0.0, 1.0), "first": (0.0, 0.5), "second": (0.5, 1.0),
         "early": (0.0, 1 / 3), "middle": (1 / 3, 2 / 3), "late": (2 / 3, 1.0)}
TARGET_RULES = ("margin", "contrast", "activity", "activity-margin")
GENERIC_SHARE = 0.001  # targeted ladders leave out this share of units: those that matter most
NOISE_WEIGHTS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


@dataclass(frozen=True)
class Ladder:
    """One way of damaging a base model, at increasing doses."""

    base: str  # base model key, e.g. "qwen2.5-1.5b"
    kind: str
    doses: tuple
    seed: int | None = None
    target: str | None = None  # MMLU-Pro subject (targeted_neuron)
    layers: str = "all"  # all, first or second half; early, middle or late third
    select: str | None = None  # targeted_neuron: one of TARGET_RULES ("margin" by default)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.layers not in SPANS:
            raise ValueError(f"layers must be one of {list(SPANS)}, got {self.layers!r}")
        if self.kind == "noise" and self.layers != "all":
            raise ValueError("noise ladders perturb every layer, so their layers must be 'all'")
        if list(self.doses) != sorted(set(self.doses)) or not self.doses or self.doses[0] <= 0:
            raise ValueError(f"doses must be positive and increasing, got {self.doses}")
        object.__setattr__(self, "seed", whole_seed(self.seed))
        if (self.kind == "targeted_neuron") != (self.target is not None):
            raise ValueError("a target subject is given for targeted_neuron ladders only")
        if self.target is not None and self.target not in PRO_SUBJECTS:
            raise ValueError(f"target must be an MMLU-Pro subject, one of {PRO_SUBJECTS}, "
                             f"got {self.target!r}")
        if self.kind != "targeted_neuron" and self.seed is None:
            raise ValueError(f"a {self.kind} ladder needs a seed")
        if self.kind == "targeted_neuron":
            object.__setattr__(self, "select", self.select or "margin")
            if self.select not in TARGET_RULES:
                raise ValueError(f"select must be one of {TARGET_RULES}, got {self.select!r}")
        elif self.select is not None:
            raise ValueError("select is for targeted_neuron ladders only")

    @property
    def unit(self) -> str | None:
        return {"random_head": "head", "noise": None}.get(self.kind, "neuron")

    @property
    def name(self) -> str:
        parts = [self.base, self.kind]
        if self.target:
            parts.append(self.target.replace(" ", "_"))
        if self.layers != "all":
            parts.append(self.layers)
        if self.select not in (None, "margin"):
            parts.append(self.select)
        if self.seed is not None:
            parts.append(f"s{self.seed}")
        return "-".join(parts)

    def recipe(self, dose: float) -> dict:
        return {"base": self.base, "kind": self.kind, "unit": self.unit, "seed": self.seed,
                "target": self.target, "layers": self.layers, "select": self.select,
                "dose": dose}


PRO_SUBJECTS = ("biology", "business", "chemistry", "computer science", "economics",
                "engineering", "health", "history", "law", "math", "other", "philosophy",
                "physics", "psychology")


def whole_seed(seed) -> int | None:
    """A seed as an int, or None for none. A table read back from a CSV gives 400.0, or NaN
    for none (its seed column mixes seeds with empty cells), and 400.0 would name and draw
    another ladder than 400."""
    if seed is None or pd.isna(seed):
        return None
    if float(seed) != int(seed):
        raise ValueError(f"a seed must be a whole number, got {seed!r}")
    return int(seed)


def plan_ladders(config: dict) -> list:
    """Every ladder a test-bed config's families describe.

    A family gives a base, a kind and its doses, plus any of: `seeds` ({start, count}),
    `targets` (one subject, a list, or "all" for the 14 MMLU-Pro subjects), `layers` (one
    span or a list) and `select` (the targeting rule). A family yields one ladder per
    combination.
    """
    ladders = []
    for fam in config["families"]:
        seeds = fam.get("seeds")
        seeds = (range(seeds["start"], seeds["start"] + seeds["count"]) if seeds else [None])
        targets = fam.get("targets", [None])
        if isinstance(targets, str):
            targets = list(PRO_SUBJECTS) if targets == "all" else [targets]
        spans = fam.get("layers", ["all"])
        spans = [spans] if isinstance(spans, str) else spans
        for target in targets:
            for span in spans:
                for seed in seeds:
                    ladders.append(Ladder(fam["base"], fam["kind"], tuple(fam["doses"]),
                                          seed=seed, target=target, layers=span,
                                          select=fam.get("select")))
    names = [lad.name for lad in ladders]
    if len(set(names)) != len(names):
        raise ValueError("two ladders have the same name")
    return ladders


def variant_id(recipe: dict, base_sha: str) -> str:
    """12-hex id of a variant: SHA-256 of its recipe and the base model's commit."""
    text = json.dumps({**recipe, "base_sha": base_sha}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def variants(ladders: list, base_shas: dict) -> pd.DataFrame:
    """One row per stage of every ladder: its id, name, ladder, stage, dose and parent."""
    rows = []
    for lad in ladders:
        parent = None
        for stage, dose in enumerate(lad.doses, 1):
            r = lad.recipe(dose)
            vid = variant_id(r, base_shas[lad.base])
            rows.append({"variant_id": vid, "name": f"{lad.name}-{stage}", "ladder": lad.name,
                         "stage": stage, "parent_id": parent, **r})
            parent = vid
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if df.variant_id.duplicated().any():
        raise ValueError("two stages have the same recipe")
    # Whole numbers with empty cells for the targeted ladders, not floats such as 400.0.
    df["seed"] = df["seed"].astype("Int64")
    return df


def in_span(layers: np.ndarray, span: str, n_layers: int) -> np.ndarray:
    lo, hi = SPANS[span]
    return (layers >= lo * n_layers - 1e-9) & (layers < hi * n_layers - 1e-9)


def unit_order(ladder: Ladder, layout: Layout, scores: pd.DataFrame | None = None,
               activity: pd.DataFrame | None = None) -> np.ndarray:
    """Every unit a ladder may zero, in the order it zeroes them. Random kinds draw their own
    stream per kind, so ladders of different kinds with equal seeds are independent. Targeted
    ladders rank by the attribution `scores` (rules margin and contrast) or by the neuron
    `activity` (rules activity and activity-margin)."""
    unit = ladder.unit
    if ladder.kind == "targeted_neuron":
        if ladder.select in ("margin", "contrast"):
            if scores is None:
                raise ValueError(f"{ladder.name}: needs the attribution scores")
            check_ranking(scores, unit, layout, f"{ladder.name}: the attribution scores")
            ranked = (specific_scores(scores, unit, ladder.target) if ladder.select == "margin"
                      else target_scores(scores, unit, ladder.target, contrast=True))
        else:
            if activity is None:
                raise ValueError(f"{ladder.name}: needs the neuron activity")
            check_ranking(activity, unit, layout, f"{ladder.name}: the neuron activity")
            ranked = activity_scores(activity, ladder.target,
                                     "max" if ladder.select == "activity-margin" else "mean")
        order = score_order(ranked)
    else:
        rng = np.random.default_rng([KINDS.index(ladder.kind), ladder.seed])
        order = rng.permutation(layout.total(unit))
    keep = in_span(order // layout.per_layer(unit), ladder.layers, layout.layers)
    order = order[keep]
    need = n_units(max(ladder.doses), layout.total(unit))
    if need > len(order):
        raise ValueError(f"{ladder.name}: the largest dose needs {need} {unit}s, "
                         f"but only {len(order)} are in {ladder.layers}")
    return order[:need]


def check_ranking(table: pd.DataFrame, unit: str, layout: Layout, what: str) -> None:
    """Stop unless a ranking table (scores or activity, one row per unit and subject) covers
    exactly this model's units, with each unit's layer and index, where given, as this layout
    places it. A table measured on another model would otherwise rank units of that model, and
    zero whichever of this model's units share their ids, without an error (the 1.5B's and
    the 7B's neurons both start at id 0 in layer 0)."""
    t = table[table.unit == unit] if "unit" in table.columns else table
    ids = t.unit_id.to_numpy(np.int64)
    total = layout.total(unit)
    if not len(ids) or ids.min() != 0 or ids.max() != total - 1 or len(np.unique(ids)) != total:
        raise ValueError(f"{what} cover {len(np.unique(ids))} {unit}s with ids "
                         f"{ids.min() if len(ids) else '-'} to {ids.max() if len(ids) else '-'}, "
                         f"but this model has {total}: are they this model's?")
    if {"layer", "index"} <= set(t.columns):
        layer, index = layout.locate(unit, ids)
        if not (np.array_equal(layer, t.layer.to_numpy()) and
                np.array_equal(index, t["index"].to_numpy())):
            raise ValueError(f"{what} place their {unit}s in other layers than this model: "
                             "are they this model's?")


def specific_scores(scores: pd.DataFrame, unit: str, target: str,
                    generic_share: float = GENERIC_SHARE) -> pd.Series:
    """Per unit id: its attribution for the target subject minus its largest attribution for
    any other subject, so a unit ranks high only if it matters more for the target than for
    every other subject. The `generic_share` of units with the highest mean attribution over
    all subjects are left out: zeroing one of them hurts every subject, more than their
    first-order attribution says (in the 1.5B, the top one, layer 27 neuron 3927, cost about
    4 points on every subject), and the mean-contrast score of cabench.ablation.target_scores
    still ranks many of them near the top."""
    s = scores[scores.unit == unit].pivot(index="unit_id", columns="category", values="attribution")
    if target not in s.columns:
        raise ValueError(f"no scores for category {target!r}; have {sorted(s.columns)}")
    margin = s[target] - s.drop(columns=target).max(axis=1)
    generic = s.mean(axis=1).sort_index(kind="stable")
    generic = generic.index[np.argsort(-generic.to_numpy(), kind="stable")]
    return margin.drop(index=generic[:int(round(generic_share * len(s)))])


def activity_scores(activity: pd.DataFrame, target: str, against: str = "mean",
                    generic_share: float = GENERIC_SHARE) -> pd.Series:
    """Per neuron id: its activity on the target subject's questions minus its mean activity
    on the other subjects' (against="mean") or its largest (against="max"), from
    cabench.ablation_scoring.neuron_activity. A neuron ranks high when it writes much more on
    the target's questions than elsewhere. The `generic_share` of neurons with the highest
    mean activity over all subjects are left out: they write strongly on every question, so
    a small relative difference ranks them high although zeroing them hurts everything."""
    s = activity.pivot(index="unit_id", columns="category", values="activity")
    if target not in s.columns:
        raise ValueError(f"no activity for category {target!r}; have {sorted(s.columns)}")
    others = s.drop(columns=target)
    score = s[target] - (others.max(axis=1) if against == "max" else others.mean(axis=1))
    generic = s.mean(axis=1).sort_index(kind="stable")
    generic = generic.index[np.argsort(-generic.to_numpy(), kind="stable")]
    return score.drop(index=generic[:int(round(generic_share * len(s)))])


def selection_inputs(base: dict, ladders) -> dict:
    """The unit rankings a base's targeted ladders need, read from the paths in its config
    entry (`scores`: attribution, `activity`: neuron activity), as unit_order's keywords."""
    rules = {lad.select for lad in ladders if lad.kind == "targeted_neuron"}
    return {"scores": (pd.read_parquet(base["scores"])
                       if rules & {"margin", "contrast"} else None),
            "activity": (pd.read_parquet(base["activity"])
                         if rules & {"activity", "activity-margin"} else None)}


def stage_units(ladder: Ladder, layout: Layout, order: np.ndarray, dose: float) -> np.ndarray:
    return order[:n_units(dose, layout.total(ladder.unit))]


def noise_names(model) -> list[str]:
    """The attention and MLP weight matrices that noise ladders perturb."""
    return [name for name, p in model.named_parameters()
            if p.ndim == 2 and any(f".{w}.weight" in name for w in NOISE_WEIGHTS)]


def noise_direction(seed: int, name: str, shape) -> "torch.Tensor":  # noqa: F821
    """A standard normal tensor fixed by the ladder's seed and the weight's name, made on the
    CPU. torch draws it with its AVX2 kernel on any x86-64 CPU with AVX2 (AVX-512 CPUs use
    the same kernel), so such machines rebuild it exactly, as Iridis's L4 and amd_student
    nodes do. Other CPUs (ARM, Apple Silicon, or ATEN_CPU_CAPABILITY=default) draw slightly
    different numbers, which moves about 1 in 100,000 bfloat16 weights by one step."""
    import torch

    key = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:15], 16)
    return torch.randn(tuple(shape), generator=torch.Generator().manual_seed(key))


class Editor:
    """Builds the stages of one ladder inside a loaded model and puts the model back.

    Zeroing ladders save the columns their largest stage zeroes and zero a prefix of the
    unit order at each stage; noise ladders keep a CPU copy of every perturbed weight and set
    it to original + dose * std * direction. Either way each stage is built from the original
    weights, so stages can be built in any order, and restore() returns exactly the original.
    close() also lets go of the saved weights: call it before the next ladder's editor is made.
    """

    def __init__(self, model, layout: Layout, ladder: Ladder, order: np.ndarray | None = None):
        import torch

        self.model, self.layout, self.ladder, self.order = model, layout, ladder, order
        self.saved = []
        with torch.no_grad():
            if ladder.kind == "noise":
                for name in noise_names(model):
                    p = model.get_parameter(name)
                    orig = p.detach().to("cpu", copy=True)
                    self.saved.append((name, orig, float(orig.float().std())))
            else:
                if order is None:
                    raise ValueError("zeroing ladders need their unit order")
                layers, index = layout.locate(ladder.unit, order)
                for layer in np.unique(layers):
                    w = model.get_parameter(param_name(ladder.unit, int(layer)))
                    cols = unit_columns(layout, ladder.unit, index[layers == layer])
                    cols = torch.as_tensor(cols, device=w.device)
                    self.saved.append((w, cols, w[:, cols].clone()))

    def stage(self, dose: float) -> None:
        import torch

        with torch.no_grad():
            if self.ladder.kind == "noise":
                for name, orig, std in self.saved:
                    p = self.model.get_parameter(name)
                    eps = noise_direction(self.ladder.seed, name, orig.shape)
                    p.copy_((orig.float() + dose * std * eps).to(p.dtype))
                return
            self.restore()
            ids = stage_units(self.ladder, self.layout, self.order, dose)
            layers, index = self.layout.locate(self.ladder.unit, ids)
            for layer in np.unique(layers):
                w = self.model.get_parameter(param_name(self.ladder.unit, int(layer)))
                cols = unit_columns(self.layout, self.ladder.unit, index[layers == layer])
                w[:, torch.as_tensor(cols, device=w.device)] = 0

    def restore(self) -> None:
        import torch

        with torch.no_grad():
            if self.ladder.kind == "noise":
                for name, orig, _ in self.saved:
                    self.model.get_parameter(name).copy_(orig)
                return
            for w, cols, values in self.saved:
                w[:, cols] = values

    def close(self) -> None:
        """restore(), then drop the saved weights. A noise ladder's CPU copy is as big as the
        model's matrices (13 GB for the 7B); kept until the next editor has saved its own,
        both copies are held at once, which runs a 7B noise job out of memory."""
        self.restore()
        self.saved = []


def apply_to_tensors(tensors: dict, layout: Layout, ladder: Ladder, order, dose: float):
    """Build one stage in a state dict (name -> tensor), in place, exactly as Editor builds it
    in a loaded model; returns the number of units zeroed (None for noise)."""
    from cabench.ablation import zero_units

    if ladder.kind == "noise":
        for name, w in tensors.items():
            if w.ndim == 2 and any(f".{x}.weight" in name for x in NOISE_WEIGHTS):
                std = float(w.float().std())
                eps = noise_direction(ladder.seed, name, w.shape)
                tensors[name] = (w.float() + dose * std * eps).to(w.dtype)
        return None
    return int(zero_units(tensors, layout, ladder.unit, stage_units(ladder, layout, order, dose)))


@dataclass
class Batch:
    rows: np.ndarray  # question positions
    suffixes: list  # each question's own tokens after the shared prefix


@dataclass
class Group:
    prefix: list  # the worked examples' tokens, shared by every question of the group
    batches: list


class BatchedScorer:
    """Multiple-choice answers for many models of one base, in batches over shared prefixes.

    Questions are encoded as lm-eval does (cabench.evaluation.encode_exam) and every option
    must be one token after its context. Consecutive questions whose contexts share at least
    `min_shared` tokens form a group; the group's common prefix runs once per model and its
    questions follow in batches of at most `batch_size` questions, `max_tokens` suffix tokens
    (padding included) and `max_cache_tokens` tokens held in the batch's cache (each question
    holds the prefix and the batch's widest suffix), shortest first. The batches depend only
    on the questions, the tokenizer and these limits, so every model of a base is asked in
    the same batches.
    """

    def __init__(self, tokenizer, rows: pd.DataFrame, prompt, choices, batch_size: int = 32,
                 max_tokens: int = 8192, max_cache_tokens: int | None = None,
                 min_shared: int = 16):
        self.question_ids = rows.question_id.astype(str).to_numpy()
        self.answers = rows.answer.astype(int).to_numpy()
        contexts, self.options = [], []
        for r in rows.to_dict("records"):
            ctx, conts = encode_exam(tokenizer, prompt(r), choices(r))
            if any(len(c) != 1 for c in conts):
                raise ValueError(f"question {r['question_id']}: an option is not one token")
            contexts.append(ctx)
            self.options.append([c[0] for c in conts])
        self.groups = []
        start = 0
        while start < len(contexts):
            end, common = start + 1, len(contexts[start]) - 1
            while end < len(contexts):
                shared = _shared(contexts[start], contexts[end])
                if shared < min_shared:
                    break
                common = min(common, shared, len(contexts[end]) - 1)
                end += 1
            idx = np.arange(start, end)
            idx = idx[np.argsort([len(contexts[i]) for i in idx], kind="stable")]
            batches, cur = [], []
            for i in idx:
                width = len(contexts[i]) - common
                n = len(cur) + 1
                if cur and (n > batch_size or width * n > max_tokens
                            or (max_cache_tokens and (common + width) * n > max_cache_tokens)):
                    batches.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                batches.append(cur)
            self.groups.append(Group(contexts[start][:common], [
                Batch(np.array(b), [contexts[i][common:] for i in b]) for b in batches]))
            start = end

    def score(self, model, device) -> pd.DataFrame:
        """question_id, answer, pred, correct and each option's log-probability."""
        import torch

        ll = [None] * len(self.question_ids)
        with torch.no_grad():
            for g in self.groups:
                pre = model.model(input_ids=torch.tensor([g.prefix], device=device),
                                  use_cache=True)  # the cache only, no logits
                for b in g.batches:
                    cache = copy.deepcopy(pre.past_key_values)
                    cache.batch_repeat_interleave(len(b.rows))
                    width = max(len(s) for s in b.suffixes)
                    ids = torch.zeros((len(b.rows), width), dtype=torch.long)
                    mask = torch.zeros((len(b.rows), len(g.prefix) + width), dtype=torch.long)
                    mask[:, :len(g.prefix)] = 1
                    for k, s in enumerate(b.suffixes):
                        ids[k, :len(s)] = torch.tensor(s)
                        mask[k, len(g.prefix):len(g.prefix) + len(s)] = 1
                    hidden = model.model(input_ids=ids.to(device),
                                         attention_mask=mask.to(device), past_key_values=cache,
                                         use_cache=True).last_hidden_state
                    last = torch.tensor([len(s) - 1 for s in b.suffixes], device=device)
                    logits = model.lm_head(hidden[torch.arange(len(b.rows), device=device), last])
                    logp = torch.log_softmax(logits.float(), dim=-1)
                    # Only the options' columns leave the GPU: copying whole vocabulary rows
                    # to the CPU grew the process by ~5 GB over MMLU (heap fragmentation).
                    picks = torch.zeros((len(b.rows), max(len(self.options[i]) for i in b.rows)),
                                        dtype=torch.long)
                    for k, i in enumerate(b.rows):
                        picks[k, :len(self.options[i])] = torch.tensor(self.options[i])
                    picked = logp.gather(1, picks.to(device)).cpu().numpy()
                    for k, i in enumerate(b.rows):
                        ll[i] = picked[k, :len(self.options[i])].copy()
        pred = np.array([int(np.argmax(x)) for x in ll])
        return pd.DataFrame({"question_id": self.question_ids, "answer": self.answers,
                             "pred": pred.astype(np.int8), "correct": pred == self.answers,
                             "ll": [x.astype(np.float32) for x in ll]})

    def summary(self) -> dict:
        batches = [(len(g.prefix), b) for g in self.groups for b in g.batches]
        widths = [(p, len(b.rows), max(len(x) for x in b.suffixes)) for p, b in batches]
        return {"questions": len(self.question_ids), "groups": len(self.groups),
                "batches": len(batches),
                "prefix_tokens": [min(len(g.prefix) for g in self.groups),
                                  max(len(g.prefix) for g in self.groups)],
                "most_suffix_tokens": max(n * w for _, n, w in widths),
                "most_cache_tokens": max(n * (p + w) for p, n, w in widths)}


def _shared(a: list, b: list) -> int:
    n = min(len(a), len(b))
    diff = np.flatnonzero(np.asarray(a[:n]) != np.asarray(b[:n]))
    return int(diff[0]) if diff.size else n


def ladder_fields(ladder: Ladder) -> dict:
    d = asdict(ladder)
    d["doses"] = json.dumps(list(ladder.doses))
    return {"ladder": ladder.name, "unit": ladder.unit, **d}
