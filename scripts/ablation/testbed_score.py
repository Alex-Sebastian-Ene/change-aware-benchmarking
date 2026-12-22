"""Score test-bed variants (cabench.testbed) on MMLU-Pro and MMLU, ladder by ladder (GPU).

    python scripts/ablation/testbed_score.py --config configs/ablation/testbed.yaml \
        --base qwen2.5-1.5b --ladders NAME,NAME --out /scratch/$USER/testbed/results \
        [--sets mmlu_pro,mmlu] [--include-base]

Loads the base model once. For each chosen ladder of the base (--ladders names them, or none
for the base model alone; --shard i/n, 1 <= i <= n, takes every n-th ladder from the i-th) it
builds each stage in the model (Editor), asks it the questions (BatchedScorer) and puts the
model back. Writes into <out>/<variant>/:
- variant.json: the recipe, variant id, parent, units zeroed, batching, and per set the
  questions, accuracy, seconds taken, GPU and --limit;
- <set>.parquet: question_id, answer, pred, correct and each option's log-probability;
and the ladder's unit order to <out>/_orders/<ladder>.npy. MMLU-Pro leaves out the 1,807
questions that picked the targeted units; --limit scores a fixed random subset (pilots).
--include-base also scores the base model as <base>-base.

A results folder holds one run. Finished sets are skipped, so a stopped job carries on when
resubmitted, but only once what is there has been checked to be this run's: the same variant
id (recipe and base commit), batching and --limit, and for a targeted ladder the same unit
order as in _orders. Otherwise the job stops before loading the model, so score a pilot or
another config into a folder of its own. --dry-run prints how each set is batched and stops
before loading the model. Keep --batch-size, --max-tokens and --max-cache-tokens the same for
every job of a base: they set the batches, and a near-tied answer can flip with its batch.
A base's config entry may also give `dtype` (default bfloat16) and `tokenizer`, a folder to
load the tokenizer from instead of the model's own (for a model whose files are broken).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cabench.ablation import Layout, base_snapshot, n_units
from cabench.ablation_scoring import TARGETING_CSV, load_model, peak_rss_gib
from cabench.evaluation import LOADERS
from cabench.testbed import (
    BatchedScorer,
    Editor,
    plan_ladders,
    selection_inputs,
    unit_order,
    variants,
)


def memory() -> str:
    """Resident memory now and at its peak, in GiB (Linux), to size the jobs."""
    try:
        with open("/proc/self/statm") as f:
            now = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except OSError:
        return "memory unknown"
    return f"RSS {now:.2f} GiB, peak {peak_rss_gib():.2f} GiB"


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    partial = path.with_name(path.name + ".partial")
    df.to_parquet(partial, index=False)
    partial.rename(path)


def write_json(info: dict, path: Path) -> None:
    """Write a JSON file whole or not at all: a job can be stopped at any moment."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(info, indent=2))
    os.replace(partial, path)


def save_order(path: Path, order: np.ndarray) -> None:
    """Save a ladder's unit order, or stop unless it equals the one an earlier job saved: a
    ranking file rewritten in between would give the ladder's later stages other units."""
    if path.exists():
        if not np.array_equal(np.load(path), order):
            raise SystemExit(f"{path.stem}: the unit order differs from the one saved in {path} "
                             "(has its ranking file changed?)")
        return
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as f:
        np.save(f, order)
    os.replace(partial, path)


def stored(folder: Path, meta: dict, batching: dict, limit, sets) -> dict | None:
    """The folder's variant.json, once it is checked to record this run's model: the same
    variant id and base commit, the same batching, and no set scored with another --limit.
    Stops otherwise, rather than label another run's answers with this run's recipe (a
    variant's folder is named by its ladder and stage, which say nothing of its doses)."""
    path = folder / "variant.json"
    if not path.exists():
        if any((folder / f"{s}.parquet").exists() for s in sets):
            raise SystemExit(f"{folder}: answers without a variant.json")
        return None
    info = json.loads(path.read_text())
    differ = [k for k in ("variant_id", "base_sha") if info.get(k) != meta[k]]
    if info.get("batching") != batching:
        differ.append("batching")
    differ += [f"{s} --limit" for s, v in info.get("sets", {}).items()
               if s in sets and v.get("limit") != limit]
    if differ:
        raise SystemExit(f"{folder} holds another run's answers ({', '.join(differ)} differ): "
                         "score into another --out")
    return info


def selected(ladders: list, names: str | None = None, shard: str | None = None) -> list:
    """The ladders --ladders names (every name must be one; "none" for none) and --shard i/n
    picks. A name that matches nothing stops the job: it would otherwise score nothing and
    end as COMPLETED, which eval_jobs.sh never resubmits."""
    if names:
        wanted = [] if names == "none" else names.split(",")
        unknown = sorted(set(wanted) - {lad.name for lad in ladders})
        if unknown:
            raise SystemExit(f"unknown ladders: {unknown}")
        ladders = [lad for lad in ladders if lad.name in set(wanted)]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        if not 1 <= i <= n:
            raise SystemExit(f"--shard {shard}: need 1 <= i <= n")
        ladders = ladders[i - 1::n]
    return ladders


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--base", required=True, help="base model key in the config")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", help="i/n: every n-th ladder of the base, from the i-th (1-based)")
    p.add_argument("--ladders", help="comma-separated ladder names, or none")
    p.add_argument("--sets", default="mmlu_pro,mmlu")
    p.add_argument("--limit", type=int, help="score a fixed random subset of each set")
    p.add_argument("--include-base", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--max-cache-tokens", type=int, default=40000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    # Fewer failed allocations as batch shapes change (before torch starts CUDA).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoTokenizer

    config = yaml.safe_load(a.config.read_text())
    base = config["bases"][a.base]
    ladders = selected([lad for lad in plan_ladders(config) if lad.base == a.base],
                       a.ladders, a.shard)
    table = variants(ladders, {a.base: base["sha"]}) if ladders else pd.DataFrame()
    model_dir = base_snapshot(base["repo"], base["sha"])
    layout = Layout.from_dir(model_dir)
    sets = a.sets.split(",")
    batching = {"batch_size": a.batch_size, "max_tokens": a.max_tokens,
                "max_cache_tokens": a.max_cache_tokens, "dtype": base.get("dtype", "bfloat16")}

    # Each model's record, checked against what its folder already holds before anything
    # slow: a folder of another run's answers stops the job here.
    metas = {}
    if a.include_base:
        metas[f"{a.base}-base"] = {"variant_id": "base", "name": f"{a.base}-base",
                                   "base": a.base, "base_sha": base["sha"], "stage": 0}
    for r in table.to_dict("records"):
        unit = r["unit"] if isinstance(r["unit"], str) else None
        metas[r["name"]] = {**{k: (None if pd.isna(v) else v) for k, v in r.items()},
                            "base_sha": base["sha"],
                            "n_units": n_units(r["dose"], layout.total(unit)) if unit else None}
    for name, meta in metas.items():
        stored(a.out / name, meta, batching, a.limit, sets)
    ranking = selection_inputs(base, ladders)

    targeting = set(pd.read_csv(TARGETING_CSV).question_id.astype(str))
    tokenizer = AutoTokenizer.from_pretrained(base.get("tokenizer", model_dir))
    t0 = time.time()
    scorers = {}
    for s in sets:
        qs = LOADERS[s]()
        rows = qs.rows[~qs.rows.question_id.isin(targeting)] if s == "mmlu_pro" else qs.rows
        if a.limit and a.limit < len(rows):
            rows = rows.sample(n=a.limit, random_state=0).sort_index()
        scorers[s] = BatchedScorer(tokenizer, rows, qs.exam_prompt, qs.exam_choices,
                                   a.batch_size, a.max_tokens, a.max_cache_tokens)
        print(f"{s}: {scorers[s].summary()}", flush=True)
    print(f"{a.base}: {len(ladders)} ladders, {len(table)} variants", flush=True)
    if a.dry_run:
        return
    model = load_model(model_dir, a.device, base.get("dtype", "bfloat16"))
    gpu = torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device
    print(f"{a.base}: {len(ladders)} ladders, {len(table)} variants; ready in "
          f"{time.time() - t0:.0f} s on {gpu}; {memory()}", flush=True)
    orders = a.out / "_orders"
    orders.mkdir(parents=True, exist_ok=True)

    def score(name: str) -> None:
        folder = a.out / name
        info = (stored(folder, metas[name], batching, a.limit, sets)
                or {**metas[name], "batching": batching, "sets": {}})
        folder.mkdir(parents=True, exist_ok=True)
        for s, scorer in scorers.items():
            path = folder / f"{s}.parquet"
            if path.exists():
                continue
            start = time.time()
            df = scorer.score(model, a.device)
            info["sets"][s] = {"questions": len(df), "accuracy": round(float(df.correct.mean()), 4),
                               "seconds": round(time.time() - start, 1), "gpu": gpu,
                               "limit": a.limit}
            # The record before the answers: a job stopped in between scores the set again,
            # while answers published first could have lost their record for good.
            write_json(info, folder / "variant.json")
            write_parquet(df, path)
            print(f"{name} {s}: accuracy {info['sets'][s]['accuracy']:.4f} in "
                  f"{info['sets'][s]['seconds']:.0f} s; {memory()}", flush=True)

    def done(name: str) -> bool:
        return all((a.out / name / f"{s}.parquet").exists() for s in scorers)

    if a.include_base:
        score(f"{a.base}-base")
    for lad in ladders:
        rows = table[table.ladder == lad.name]
        if all(done(v) for v in rows.name):
            continue
        order = unit_order(lad, layout, **ranking) if lad.unit else None
        if order is not None:
            save_order(orders / f"{lad.name}.npy", order)
        editor = Editor(model, layout, lad, order)
        try:
            for r in rows.to_dict("records"):
                if done(r["name"]):
                    continue
                editor.stage(r["dose"])
                score(r["name"])
        finally:
            editor.close()  # restores the model and frees this ladder's saved weights
    print(json.dumps({"peak_rss_gib": peak_rss_gib(),
                      "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                      if a.device.startswith("cuda") else None}), flush=True)


if __name__ == "__main__":
    main()
