"""Write the ablated copies a config describes and add each to the lineage table (CPU).

Each variant is <out>/<variant>/model (load it like any model) plus
<out>/<variant>/ablation.json. Variants already written are skipped, so rerunning after a
timeout carries on where it stopped. --dry-run lists the variants without writing. A run
that writes prints each variant's time and, at the end, the peak memory, to size the next
job.

    python scripts/ablation/make_variants.py --config configs/ablation/qwen2.5-1.5b.yaml \
        --scores /scratch/$USER/ablation/scores/qwen2.5-1.5b/scores.parquet \
        --out /scratch/$USER/ablation/variants [--dry-run] [--only NAME ...]
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from cabench.ablation import (
    Layout,
    append_lineage,
    base_snapshot,
    plan,
    select_units,
    write_variant,
)
from cabench.ablation_scoring import peak_rss_gib


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="folder that holds the variants")
    p.add_argument("--scores", type=Path, help="scores.parquet; needed for targeted groups")
    p.add_argument("--lineage", type=Path, help="default: <out>/lineage.csv")
    p.add_argument("--only", nargs="+", help="write only these variant names")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    config = yaml.safe_load(a.config.read_text())
    base = config["base"]
    recipe = f"{a.config.as_posix()}@{hashlib.sha256(a.config.read_bytes()).hexdigest()[:12]}"
    specs = [s for s in plan(config) if not a.only or s.name in a.only]
    lineage = a.lineage or a.out / "lineage.csv"
    model_dir = base_snapshot(base["repo"], base["sha"])
    layout = Layout.from_dir(model_dir)
    scores = pd.read_parquet(a.scores) if a.scores else None
    listed = set(pd.read_csv(lineage).variant) if lineage.exists() else set()

    written, start = 0, time.time()
    for spec in specs:
        ids = select_units(spec, layout, scores)
        out = a.out / spec.name
        if a.dry_run:
            state = "written" if out.exists() else "to write"
            print(f"{spec.name}: {len(ids)} of {layout.total(spec.unit)} {spec.unit}s ({state})")
            continue
        if out.exists():
            record = json.loads((out / "ablation.json").read_text())
            print(f"{spec.name}: already written")
        else:
            t0 = time.time()
            meta = {"variant": spec.name, "base_repo": base["repo"], "base_sha": base["sha"],
                    "selection": spec.selection, "target": spec.target or "",
                    "contrast": spec.contrast if spec.selection == "targeted" else "",
                    "dose": spec.dose, "seed": "" if spec.seed is None else spec.seed,
                    "recipe": recipe}
            record = write_variant(model_dir, out, layout, spec.unit, ids, meta)
            written += 1
            print(f"{spec.name}: {len(ids)} {spec.unit}s zeroed, model_id {record['model_id']}, "
                  f"{time.time() - t0:.0f} s", flush=True)
        if spec.name not in listed:
            append_lineage(lineage, {**record, "model_repo": f"ablation/{spec.name}",
                                     "path": str(out / "model")})
            listed.add(spec.name)
    print(f"{len(specs)} variants; lineage: {lineage}")
    if written:
        seconds = time.time() - start
        print(f"wrote {written} in {seconds:.0f} s ({seconds / written:.0f} s each); "
              f"peak memory {peak_rss_gib()} GiB")


if __name__ == "__main__":
    main()
