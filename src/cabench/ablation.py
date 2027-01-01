"""Zero attention heads or MLP neurons in a Qwen2 model and save each ablated copy as a model.

Forgetting study, owner S. Ene. A head is removed by zeroing its columns of the attention
output projection (o_proj), a neuron by zeroing its column of the MLP down projection
(down_proj). Qwen2 has no bias on either, so a zeroed unit contributes exactly nothing, and
because these are plain weight edits an ablated copy loads like any model and can be
evaluated by the pinned harness.

Units of one type are numbered layer by layer: unit u is index u % per_layer of layer
u // per_layer. A dose is a fraction of all units of one type. Doses are nested: the units
for a dose are the first ones of one ordering (a random permutation for one seed, or a
ranking by score), so a larger dose removes everything a smaller one does.

Each variant is a folder `<variant>/model/` (the model files) plus `<variant>/ablation.json`
(what was done). model_id hashes the model folder; the pinned harness checks it before an
evaluation and the matrix stores it as the model revision.
"""

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

UNITS = ("head", "neuron")
SELECTIONS = ("random", "targeted")
LINEAGE_COLUMNS = (
    "variant", "model_repo", "model_id", "path", "base_repo", "base_sha", "unit", "selection",
    "target", "contrast", "dose", "n_units", "seed", "recipe", "created_utc",
)


@dataclass(frozen=True)
class Layout:
    """How many heads and neurons a model has, read from its config.json."""

    layers: int
    heads: int
    head_dim: int
    neurons: int  # MLP intermediate size, per layer

    @classmethod
    def from_config(cls, config: dict) -> "Layout":
        heads = config["num_attention_heads"]
        head_dim = config.get("head_dim") or config["hidden_size"] // heads
        return cls(config["num_hidden_layers"], heads, head_dim, config["intermediate_size"])

    @classmethod
    def from_dir(cls, model_dir) -> "Layout":
        return cls.from_config(json.loads((Path(model_dir) / "config.json").read_text()))

    def per_layer(self, unit: str) -> int:
        if unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
        return self.heads if unit == "head" else self.neurons

    def total(self, unit: str) -> int:
        return self.layers * self.per_layer(unit)

    def locate(self, unit: str, unit_ids) -> tuple[np.ndarray, np.ndarray]:
        """(layer, index within the layer) of each unit."""
        ids = np.asarray(unit_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= self.total(unit)):
            raise ValueError(f"{unit} ids must lie in [0, {self.total(unit)})")
        return np.divmod(ids, self.per_layer(unit))


MODEL_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"]


def base_snapshot(repo: str, sha: str) -> Path:
    """Folder of a model at a pinned commit in the Hugging Face cache (no download).

    A snapshot fetched without the repository's other files (README, licence, a duplicate
    pytorch_model.bin) still counts, as long as the files a model loads from are there.
    """
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo, revision=sha, local_files_only=True))
    except Exception as e:
        if type(e).__name__ != "IncompleteSnapshotError":
            raise
        return Path(snapshot_download(repo, revision=sha, local_files_only=True,
                                      allow_patterns=MODEL_FILES))


def load_tokenizer(model_dir):
    """The tokenizer in a model's folder.

    Mistral's recent models come with their own tokenizer (tekken.json) and a converted
    tokenizer.json that splits some words elsewhere; transformers mends it only when asked.
    Yi's puts no space before a text, but transformers adds one to every Llama tokenizer.
    """
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    mend = {"fix_mistral_regex": True} if (Path(model_dir) / "tekken.json").exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, **mend)
    own = Path(model_dir) / "tokenizer.json"
    if own.exists():
        ids = Tokenizer.from_file(str(own)).encode("A", add_special_tokens=False).ids
        if tokenizer("A", add_special_tokens=False)["input_ids"] != ids:
            return AutoTokenizer.from_pretrained(model_dir, add_prefix_space=False, **mend)
    return tokenizer


def param_name(unit: str, layer: int) -> str:
    """The weight whose columns carry the unit's output."""
    if unit == "head":
        return f"model.layers.{layer}.self_attn.o_proj.weight"
    if unit == "neuron":
        return f"model.layers.{layer}.mlp.down_proj.weight"
    raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")


def unit_columns(layout: Layout, unit: str, index) -> np.ndarray:
    """Column indices of param_name(unit, layer) that belong to the given units of one layer."""
    index = np.asarray(index, dtype=np.int64)
    if unit == "head":
        return (index[:, None] * layout.head_dim + np.arange(layout.head_dim)).ravel()
    layout.per_layer(unit)
    return index


def n_units(dose: float, total: int) -> int:
    """How many units a dose removes: round(dose * total), but at least one for a dose > 0."""
    if not 0 <= dose <= 1:
        raise ValueError(f"dose must be a fraction in [0, 1], got {dose}")
    k = int(round(dose * total))
    return max(k, 1) if dose > 0 else 0


def random_order(layout: Layout, unit: str, seed: int) -> np.ndarray:
    """A random ordering of all units of one type; each seed is one random draw."""
    return np.random.default_rng(seed).permutation(layout.total(unit))


def score_order(scores: pd.Series) -> np.ndarray:
    """Unit ids from highest to lowest score (ties by unit id), from scores indexed by unit id."""
    s = scores.sort_index(kind="stable")
    return s.index.to_numpy()[np.argsort(-s.to_numpy(), kind="stable")]


def target_scores(scores: pd.DataFrame, unit: str, target: str, contrast: bool = True) -> pd.Series:
    """Score per unit id for removing one subject.

    scores has one row per (unit, unit_id, category) with `attribution`, the mean estimated
    rise in the answer loss when the unit is zeroed. With contrast, a unit's score is its
    attribution for the target minus its mean over the other subjects, so the top units
    matter for the target more than for everything else rather than for all subjects at once.
    """
    s = scores[scores.unit == unit].pivot(index="unit_id", columns="category", values="attribution")
    if target not in s.columns:
        raise ValueError(f"no scores for category {target!r}; have {sorted(s.columns)}")
    if not contrast:
        return s[target]
    return s[target] - s.drop(columns=target).mean(axis=1)


def zero_units(tensors: dict, layout: Layout, unit: str, unit_ids) -> int:
    """Zero the units' columns in a state dict of tensors (name -> tensor), in place."""
    import torch

    layers, index = layout.locate(unit, unit_ids)
    for layer in np.unique(layers):
        w = tensors[param_name(unit, int(layer))]
        cols = torch.as_tensor(unit_columns(layout, unit, index[layers == layer]))
        w[:, cols] = 0
    return len(index)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def model_id(model_dir) -> str:
    """40-hex id of a model folder: SHA-256 over every file's relative path and SHA-256.

    It has the shape of a commit so the pinned harness accepts it as a model revision. Keep
    it in step with cabench.harness.verify.local_model_id.
    """
    root = Path(model_dir)
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f"{path.relative_to(root).as_posix()}\0{file_sha256(path)}\n".encode())
    return h.hexdigest()[:40]


def weight_files(model_dir) -> dict:
    """Weight name -> safetensors file name, from the shard index or the single file."""
    from safetensors import safe_open

    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(model_dir / "model.safetensors", "pt") as f:
        return {name: "model.safetensors" for name in f.keys()}


def zeroed_units(model_dir, layout: Layout, unit: str) -> np.ndarray:
    """Sorted ids of the units whose weights are all zero in a saved model."""
    import torch
    from safetensors import safe_open

    model_dir = Path(model_dir)
    where = weight_files(model_dir)
    found = []
    for layer in range(layout.layers):
        name = param_name(unit, layer)
        with safe_open(model_dir / where[name], "pt") as f:
            dead = (f.get_tensor(name) == 0).all(dim=0)  # one entry per column
        if unit == "head":
            dead = dead.view(layout.heads, layout.head_dim).all(dim=1)
        found.append(layer * layout.per_layer(unit) + torch.nonzero(dead).flatten().numpy())
    return np.concatenate(found)


def safetensors_header(path) -> dict:
    """The JSON header of a safetensors file: name -> {dtype, shape, data_offsets}, plus
    "__metadata__" when the file has any."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(size))


def weight_specs(model_dir) -> dict:
    """Weight name -> (safetensors dtype such as "BF16", shape) for a saved model."""
    model_dir = Path(model_dir)
    specs = {}
    for shard in sorted(set(weight_files(model_dir).values())):
        header = safetensors_header(model_dir / shard)
        specs.update({name: (h["dtype"], h["shape"]) for name, h in header.items()
                      if name != "__metadata__"})
    return specs


def _start(out_dir: Path) -> Path:
    """A fresh `<out_dir>.partial/model` folder to write a model into."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; saved models are never overwritten")
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    (partial / "model").mkdir(parents=True)
    return partial


def _copy_base(base_dir, model_out: Path, skip=()) -> None:
    for src in Path(base_dir).iterdir():
        if src.is_file() and src.name not in skip:
            shutil.copyfile(src, model_out / src.name)  # follows Hub-cache symlinks


def _finish(partial: Path, out_dir: Path, record: dict, record_name: str) -> dict:
    """Add model_id and the time to the record, save it next to the model, publish the folder."""
    record = {**record, "model_id": model_id(partial / "model"),
              "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (partial / record_name).write_text(json.dumps(record, indent=2))
    partial.rename(out_dir)
    return record


def write_weights(base_dir, out_dir, tensors: dict, meta: dict,
                  record_name: str = "finetune.json") -> dict:
    """Save new weights for a base model as out_dir/model, with out_dir/<record_name>.

    `tensors` must have exactly the base model's weight names, dtypes and shapes. They are
    saved in the base's shard files, and every other file (config, tokenizer) is copied from
    the base unchanged, so the result loads like the base. As in write_variant, the folder
    stays `.partial` until the saved weights have been read back and match.
    """
    import torch
    from safetensors.torch import save_file

    base_dir, out_dir = Path(base_dir), Path(out_dir)
    specs = weight_specs(base_dir)
    if set(tensors) != set(specs):
        raise ValueError(f"weights differ from the base's: {len(set(specs) - set(tensors))} "
                         f"missing, {len(set(tensors) - set(specs))} extra")
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    for name, (dtype, shape) in specs.items():
        t = tensors[name]
        if t.dtype != dtypes[dtype] or list(t.shape) != list(shape):
            raise ValueError(f"{name}: {t.dtype} {list(t.shape)}, base has {dtype} {shape}")

    where = weight_files(base_dir)
    shards = sorted(set(where.values()))
    partial = _start(out_dir)
    model_out = partial / "model"
    _copy_base(base_dir, model_out, skip=set(shards))
    for shard in shards:
        metadata = safetensors_header(base_dir / shard).get("__metadata__") or {"format": "pt"}
        save_file({n: tensors[n] for n, s in where.items() if s == shard}, model_out / shard,
                  metadata=metadata)
    for shard in shards:
        _check_read_back(model_out / shard, tensors, out_dir, partial)
    return _finish(partial, out_dir, meta, record_name)


def _check_read_back(path: Path, tensors: dict, out_dir: Path, partial: Path) -> None:
    """Fail, leaving the folder `.partial`, unless every tensor in `path` equals `tensors`."""
    import torch
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        for name in f.keys():
            if not torch.equal(f.get_tensor(name), tensors[name]):
                raise RuntimeError(f"{out_dir.name}: {name} reads back differently; left "
                                   f"unfinished in {partial}")


def write_variant(base_dir, out_dir, layout: Layout, unit: str, unit_ids, meta: dict) -> dict:
    """Copy the base model to out_dir/model, zero the units, write out_dir/ablation.json.

    Writes into a `.partial` folder first and renames it at the end, so an interrupted job
    never leaves something that looks finished. Before the rename it reads the saved weights
    back and fails unless the zeroed units are exactly the chosen ones (plus any already zero
    in the base). Refuses to overwrite an existing variant.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    out_dir = Path(out_dir)
    partial = _start(out_dir)
    model_out = partial / "model"
    _copy_base(base_dir, model_out)

    layers, _ = layout.locate(unit, unit_ids)
    needed = {param_name(unit, int(layer)) for layer in np.unique(layers)}
    where = weight_files(model_out)
    for shard in sorted({where[name] for name in needed}):
        path = model_out / shard
        with safe_open(path, "pt") as f:
            metadata = f.metadata() or {"format": "pt"}
        tensors = load_file(path)
        zero_units(tensors, layout, unit, unit_ids)
        save_file(tensors, path, metadata=metadata)
        del tensors

    expected = np.union1d(np.asarray(unit_ids, dtype=np.int64),
                          zeroed_units(base_dir, layout, unit))
    if not np.array_equal(zeroed_units(model_out, layout, unit), expected):
        raise RuntimeError(f"{out_dir.name}: the saved weights don't have exactly the chosen "
                           f"{unit}s zeroed; left unfinished in {partial}")

    record = {**meta, "unit": unit, "n_units": len(unit_ids),
              "unit_ids": sorted(int(u) for u in unit_ids)}
    return _finish(partial, out_dir, record, "ablation.json")


@dataclass(frozen=True)
class VariantSpec:
    name: str
    unit: str
    selection: str
    dose: float
    seed: int | None = None  # random selection only
    target: str | None = None  # targeted selection only
    contrast: bool = True


def plan(config: dict) -> list[VariantSpec]:
    """Expand an ablation config's groups into one spec per variant."""
    prefix = config["name"]
    specs = []
    for group in config["groups"]:
        unit, selection = group["unit"], group["selection"]
        if unit not in UNITS or selection not in SELECTIONS:
            raise ValueError(f"bad group {group}: unit in {UNITS}, selection in {SELECTIONS}")
        for dose in group["doses"]:
            n_units(dose, 1)  # validates the dose
            if selection == "random":
                for seed in group.get("seeds", [0]):
                    name = f"{prefix}-{unit}-random-d{dose:g}-s{seed}"
                    specs.append(VariantSpec(name, unit, selection, float(dose), seed=int(seed)))
            else:
                target, contrast = group["target"], bool(group.get("contrast", True))
                name = f"{prefix}-{unit}-targeted-{target.replace(' ', '_')}-d{dose:g}"
                specs.append(VariantSpec(name, unit, selection, float(dose), target=target,
                                         contrast=contrast))
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("the config gives two variants the same name")
    return specs


def select_units(spec: VariantSpec, layout: Layout,
                 scores: pd.DataFrame | None = None) -> np.ndarray:
    """The unit ids a spec zeroes."""
    total = layout.total(spec.unit)
    if spec.selection == "random":
        order = random_order(layout, spec.unit, spec.seed)
    else:
        if scores is None:
            raise ValueError(f"{spec.name} is targeted and needs unit scores")
        order = score_order(target_scores(scores, spec.unit, spec.target, spec.contrast))
        if len(order) != total:
            raise ValueError(f"scores cover {len(order)} of {total} {spec.unit}s")
    return np.sort(order[: n_units(spec.dose, total)])


def append_lineage(csv_path, record: dict, columns=LINEAGE_COLUMNS) -> None:
    """Add one saved model to a lineage table; a variant name may appear only once."""
    csv_path = Path(csv_path)
    row = pd.DataFrame([{c: record.get(c) for c in columns}])
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        if record["variant"] in set(existing.variant):
            raise ValueError(f"{record['variant']} is already in {csv_path}")
        row.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        row.to_csv(csv_path, index=False)
