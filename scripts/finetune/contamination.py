"""Which evaluation questions a fine-tuning dataset copies, so results can leave them out (CPU).

    python scripts/finetune/contamination.py --data /scratch/$USER/finetune/data/medmcqa \
        --sets medmcqa,medqa,pubmedqa,mmlu,mmlu_pro --out /scratch/$USER/evals/contamination

Runs the copy check that cleaned the training data against MMLU-Pro
(cabench.finetune.overlapping) between each set's questions and the items the runs trained
on: train.parquet's ids, with their questions and options from the pinned source, plus (for
MetaMathQA) the original problems the rewrites come from, as prepare_data.py checked them.
The check runs from both sides (copied_questions), so every question that copies a training
item is found, repeats included. Writes <out>/<data folder name>.csv with set, question_id,
the training item's id and the reason, one row per question and item found, and prints how
many questions of each set are flagged.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cabench.evaluation import LOADERS, gsm8k_questions
from cabench.finetune import ADAPTERS, load_source, overlapping, words

N_WORDS, SAME_OPTIONS = 13, 3  # overlapping()'s defaults, which could_match() must follow


def option_keys(opts) -> set[str]:
    """Options as overlapping() compares them: normalised words, empty ones dropped."""
    return {k for k in (" ".join(words(o)) for o in opts) if k}


def could_match(items: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Which training items could copy one of the set's questions under overlapping()'s rules,
    from either side: those sharing a 13-word sequence, or at least 3 options, with the set.
    No other item can match, so checking only these finds the same copies, and the set's
    side does not have to index every training item (about 400,000 for MetaMathQA)."""
    grams, keys = set(), set()
    for question, opts in zip(rows.question, rows.options, strict=True):
        w = words(question)
        grams.update(" ".join(w[k:k + N_WORDS]) for k in range(len(w) - N_WORDS + 1))
        keys |= option_keys(opts)
    keep = []
    for question, opts in zip(items.question, items.options, strict=True):
        w = words(question)
        keep.append(any(" ".join(w[k:k + N_WORDS]) in grams
                        for k in range(len(w) - N_WORDS + 1))
                    or len(option_keys(opts) & keys) >= SAME_OPTIONS)
    return np.array(keep, dtype=bool)


def copied_questions(items: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Every question of one set that copies a training item: question_id, the training
    item's id and the reason, one row per (question, item) found, sorted.

    The check runs from both sides. overlapping() names one test question per training item,
    so the training side alone finds a question repeated in the set only once. The set's side
    (each question against the training items, as testbed_truth.copies() does) finds every
    question that copies an item. The training side also flags a set question that holds a
    much shorter training question, which the set's side misses.
    """
    items = items[could_match(items, rows)]
    questions = pd.DataFrame({"id": rows.question_id.astype(str).to_numpy(),
                              "question": rows.question.to_numpy(),
                              "options": [list(o) for o in rows.options]})
    training = pd.DataFrame({"question_id": items.id.to_numpy(),
                             "question": items.question.to_numpy(),
                             "options": [list(o) for o in items.options]})
    from_set = overlapping(questions, training).rename(
        columns={"id": "question_id", "question_id": "id"})
    from_training = overlapping(items, rows).astype({"question_id": str})
    found = pd.concat([from_set, from_training], ignore_index=True)
    found = found.drop_duplicates(["question_id", "id"]).sort_values(["question_id", "id"])
    return found[["question_id", "id", "reason"]].reset_index(drop=True)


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
        hits = copied_questions(items, rows)
        hits.insert(0, "set", s)
        found.append(hits)
        reasons = hits.drop_duplicates("question_id").reason.value_counts().to_dict()
        print(f"{s}: {hits.question_id.nunique()} of {len(rows)} questions have a copy in "
              f"training ({hits.id.nunique()} training items; {reasons})", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{a.data.name}.csv"
    pd.concat(found, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
