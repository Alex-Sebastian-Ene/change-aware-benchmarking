"""Write chosen test-bed variants out as models, for the pinned harness to evaluate (CPU).

    python scripts/ablation/testbed_weights.py --config configs/ablation/testbed.yaml \
        --base qwen2.5-1.5b --per-kind 2 --results /scratch/$USER/testbed/results \
        --out /scratch/$USER/testbed/weights

For each kind of ladder, the first --per-kind ladders of the base (in plan order) are written at
every stage (or the ladders --ladders names), so whole ladders can be checked; --only writes
just the named variants (a timing run): <out>/<variant>/model holds the base's files with
the stage's weights and <out>/<variant>/ablation.json its recipe, variant id and parent.
<out>/lineage.csv lists every variant as the lineage tables of submit_evals.sh and
scripts/finetune/evaluate.py do (variant, model_repo, model_id, path first; model_repo is
testbed/<variant>), with its recipe. The weights are built from the recipe exactly as
testbed_score.py builds them in the GPU (the same unit order, the same seeded noise added in
float32 to the same bfloat16 weights), and each copy is read back before its folder is
published (cabench.ablation.write_weights). With --results, a targeted ladder's unit order
must equal the one testbed_score.py saved there (_orders), so the written weights are the
scored ones even if the ranking file has changed.

A variant already written is not written again, but is listed in lineage.csv if it is not
yet (after checking its ablation.json is this recipe's), so a stopped job can be rerun, and
lineage.csv rebuilt by moving it aside and rerunning. Only a base scored in its files' own
dtype and with its own tokenizer can be written out: the model written would not be the one
scored otherwise.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cabench.ablation import (
    Layout,
    append_lineage,
    base_snapshot,
    weight_files,
    weight_specs,
    write_weights,
)
from cabench.ablation_scoring import peak_rss_gib
from cabench.testbed import (
    KINDS,
    apply_to_tensors,
    plan_ladders,
    selection_inputs,
    unit_order,
    variants,
)

COLUMNS = ("variant", "model_repo", "model_id", "path", "variant_id", "ladder", "stage",
           "parent_id", "base", "base_sha", "kind", "unit", "seed", "target", "layers", "select",
           "dose", "n_units", "created_utc")
FILE_DTYPES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32"}


def base_tensors(model_dir: Path) -> dict:
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(set(weight_files(model_dir).values())):
        tensors.update(load_file(model_dir / shard))
    return tensors


def check_base(name: str, base: dict, model_dir: Path) -> None:
    """Stop unless a base is scored as its files are: in their dtype, with their tokenizer."""
    if base.get("tokenizer"):
        raise SystemExit(f"{name} is scored with the tokenizer in {base['tokenizer']}, but a "
                         "written model would carry its snapshot's own")
    dtype = base.get("dtype", "bfloat16")
    held = sorted({d for d, _ in weight_specs(model_dir).values()})
    if held != [FILE_DTYPES.get(dtype)]:
        raise SystemExit(f"{name} is scored in {dtype} but its files hold {held}: a written "
                         "model would not be the scored one")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--per-kind", type=int, default=2)
    p.add_argument("--ladders", help="comma-separated ladder names, instead of --per-kind")
    p.add_argument("--only", help="comma-separated variant names: write only these")
    p.add_argument("--results", type=Path,
                   help="testbed_score.py's --out: check targeted unit orders against its own")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    config = yaml.safe_load(a.config.read_text())
    base = config["bases"][a.base]
    ladders = [lad for lad in plan_ladders(config) if lad.base == a.base]
    if a.ladders:
        wanted = set(a.ladders.split(","))
        chosen = [lad for lad in ladders if lad.name in wanted]
        unknown = wanted - {x.name for x in chosen}
        if unknown:
            raise SystemExit(f"unknown ladders: {sorted(unknown)}")
    else:
        chosen = [lad for kind in KINDS
                  for lad in [x for x in ladders if x.kind == kind][:a.per_kind]]
    table = variants(chosen, {a.base: base["sha"]})
    if a.only:
        table = table[table.name.isin(a.only.split(","))]
        chosen = [lad for lad in chosen if lad.name in set(table.ladder)]
    start = time.time()
    model_dir = base_snapshot(base["repo"], base["sha"])
    check_base(a.base, base, model_dir)
    layout = Layout.from_dir(model_dir)
    ranking = selection_inputs(base, chosen)
    lineage = a.out / "lineage.csv"
    listed = {}  # variant -> model_id
    if lineage.exists():
        old = pd.read_csv(lineage, dtype=str)
        if tuple(old.columns) != COLUMNS:
            raise SystemExit(f"{lineage} has other columns than this script writes: move it "
                             "aside and rerun to rebuild it from the variants' ablation.json")
        listed = dict(zip(old.variant, old.model_id, strict=True))
    original = None  # the base's weights, loaded once a variant is to be written
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(chosen)} ladders, {len(table)} variants of {a.base}", flush=True)
    for lad in chosen:
        order = unit_order(lad, layout, **ranking) if lad.unit else None
        saved = a.results / "_orders" / f"{lad.name}.npy" if a.results else None
        if order is not None and saved and saved.exists() and not np.array_equal(np.load(saved),
                                                                                  order):
            raise SystemExit(f"{lad.name}: the unit order differs from the one scored ({saved}); "
                             "has the ranking file changed?")
        for r in table[table.ladder == lad.name].to_dict("records"):
            meta = {k: (None if pd.isna(v) else v) for k, v in r.items()}
            out_dir = a.out / r["name"]
            if out_dir.exists():
                record = json.loads((out_dir / "ablation.json").read_text())
                if (record.get("variant_id"), record.get("base_sha")) != (r["variant_id"],
                                                                          base["sha"]):
                    raise SystemExit(f"{out_dir} holds another recipe's model")
                record = {**record, **meta}  # the recipe as planned: whole-number seeds
                print(f"{r['name']}: written already", flush=True)
            else:
                if original is None:
                    original = base_tensors(model_dir)
                tensors = {k: v.clone() for k, v in original.items()}
                n = apply_to_tensors(tensors, layout, lad, order, r["dose"])
                meta.update({"variant": r["name"], "base_sha": base["sha"], "n_units": n})
                record = write_weights(model_dir, out_dir, tensors, meta,
                                       record_name="ablation.json")
                del tensors
                print(f"{r['name']}: model_id {record['model_id']}", flush=True)
            if r["name"] in listed:
                if listed[r["name"]] != record["model_id"]:
                    raise SystemExit(f"{lineage} lists {r['name']} with another model_id")
                continue
            append_lineage(lineage, {**record, "variant": r["name"],
                                     "model_repo": f"testbed/{r['name']}",
                                     "path": str(out_dir / "model")}, columns=COLUMNS)
            listed[r["name"]] = record["model_id"]
    print(json.dumps({"variants": len(table), "seconds": round(time.time() - start, 1),
                      "peak_rss_gib": peak_rss_gib()}), flush=True)


if __name__ == "__main__":
    main()
