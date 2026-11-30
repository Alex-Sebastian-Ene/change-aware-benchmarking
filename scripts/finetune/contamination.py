"""Which evaluation questions a fine-tuning dataset copies, so results can leave them out (CPU).

    python scripts/finetune/contamination.py --data /scratch/$USER/finetune/data/medmcqa \
        --sets medmcqa,medqa,pubmedqa,mmlu,mmlu_pro --out /scratch/$USER/evals/contamination

Runs the copy check that cleaned the training data against MMLU-Pro
(cabench.finetune.overlapping) between each set's questions and the items the runs trained
on: train.parquet's ids, with their questions and options from the pinned source, plus (for
MetaMathQA) the original problems the rewrites come from, as prepare_data.py checked them.
Writes <out>/<data folder name>.csv with set, question_id, the training item's id and the
reason, and prints how many questions of each set are flagged.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from cabench.evaluation import LOADERS, gsm8k_questions
from cabench.finetune import ADAPTERS, load_source, overlapping


def trained_items(data: Path) -> tuple[pd.DataFrame, dict]:
    """id, question and options of every item a run on this prepared data trained on."""
    prepared = json.loads((data / "prepare.json").read_text())
    source = load_source(prepared["dataset"], prepared["dataset_sha"],
                         ADAPTERS[prepared["adapter"]])
    trained = set(pd.read_parquet(data / "train.parquet", columns=["id"]).id)
    items = pd.concat(source.values(), ignore_index=True).drop_duplicates("id")
    items = items[items.id.isin(trained)]
    if len(items) != len(trained):
        raise SystemExit(f"{len(trained) - len(items)} trained ids are not in the source")
    if (items.group != items.id).any():
        originals = items.drop_duplicates("group")
        items = pd.concat([items, pd.DataFrame({"id": "original of " + originals.id,
                                                "question": originals.group,
                                                "options": [[]] * len(originals)})],
                          ignore_index=True)
    return items[["id", "question", "options"]], prepared


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True, help="folder from prepare_data.py")
    p.add_argument("--sets", default="medmcqa,medqa,pubmedqa,mmlu,mmlu_pro")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    items, prepared = trained_items(a.data)
    print(f"{len(items)} training items (with any originals) from "
          f"{prepared['dataset']}@{prepared['dataset_sha']}")
    found = []
    for s in a.sets.split(","):
        if s == "gsm8k":
            rows = gsm8k_questions()[0]
            rows = rows.assign(options=[()] * len(rows))
        else:
            rows = LOADERS[s]().rows
        hits = overlapping(items, rows)
        hits.insert(0, "set", s)
        found.append(hits)
        reasons = hits.drop_duplicates("question_id").reason.value_counts().to_dict()
        print(f"{s}: {hits.question_id.nunique()} of {len(rows)} questions have a copy in "
              f"training ({len(hits)} training items; {reasons})", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{a.data.name}.csv"
    pd.concat(found, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
