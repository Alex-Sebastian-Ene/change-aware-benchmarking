"""Map our MMLU question ids to efficbench's item ids, by question text (CPU, no GPU).

    python scripts/ablation/efficbench_map.py \
        --picks data/processed/mmlu_choices_parts/KnutJaegersberg__Qwen-1_8B-Llamafied.parquet \
        --items data/processed/efficbench_mmlu/items.csv --out mmlu_efficbench_items.csv

efficbench's MMLU matrix numbers each subject's questions in the order of the Open LLM
Leaderboard's details files, not cais/mmlu's: its `abstract_algebra_0` is not our
`abstract_algebra/0` (by position only 26% of answer keys agree, which is chance).
scripts/baselines/answer_choices.py matched those files to the matrix and kept each question's
text as `key` in its per-model parts files; this builds the same key from our questions and
joins on it. Questions whose text and options appear twice in a subject (27 in MMLU) are
paired in order of appearance and flagged.

Checked on 30 Nov 2026 with KnutJaegersberg/Qwen-1_8B-Llamafied, scored by the test bed's
scorer in float16 (configs/ablation/efficbench_check.yaml): matched by text, it picked the
leaderboard's option on 99.66% of 13,988 questions, and all 48 differences were near-ties
(top two options within 0.05 nats).
"""

import argparse
from pathlib import Path

import pandas as pd

from cabench.evaluation import LOADERS

LETTERS = "ABCD"


def last_block(text: str) -> str:
    """As answer_choices.last_block: the text after the last blank line, spaces collapsed."""
    return " ".join(text.rsplit("\n\n", 1)[-1].split())


def prompt_key(question: str, options) -> str:
    """As answer_choices.prompt_key: a question and its options as a leaderboard prompt has them."""
    lines = [f"{letter}. {str(o).strip()}" for letter, o in zip(LETTERS, options, strict=True)]
    return last_block("\n".join([question.strip(), *lines]))


def build_map(rows: pd.DataFrame, picks: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    ours = rows.assign(key=[prompt_key(q, o) for q, o in zip(rows.question, rows.options,
                                                           strict=True)])
    ours = ours.assign(copy=ours.groupby(["subject", "key"]).cumcount())
    theirs = picks[["subject", "item_idx", "key"]].drop_duplicates("item_idx")
    theirs = theirs.assign(copy=theirs.groupby(["subject", "key"]).cumcount())
    both = ours.merge(theirs, on=["subject", "key", "copy"], how="left", validate="one_to_one")
    dup = ours.groupby(["subject", "key"]).key.transform("size") > 1
    both = both.assign(duplicate_text=dup.to_numpy())
    both = both.merge(items[["item_idx", "item_id"]], on="item_idx", how="left")
    return both[["question_id", "subject", "item_idx", "item_id", "duplicate_text"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--picks", type=Path, required=True, help="an answer_choices.py parts file")
    p.add_argument("--items", type=Path, required=True, help="efficbench items.csv")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    table = build_map(LOADERS["mmlu"]().rows, pd.read_parquet(a.picks), pd.read_csv(a.items))
    missing = int(table.item_idx.isna().sum())
    if missing:
        raise SystemExit(f"{missing} of our questions have no efficbench item")
    if table.item_idx.duplicated().any():
        raise SystemExit("two of our questions map to one efficbench item")
    table.assign(item_idx=table.item_idx.astype(int)).to_csv(a.out, index=False)
    same = int((table.item_id == table.question_id.str.replace("/", "_")).sum())
    print(f"{len(table)} questions mapped ({int(table.duplicate_text.sum())} with duplicate "
          f"text, paired in order); {same} keep the same position", flush=True)


if __name__ == "__main__":
    main()
