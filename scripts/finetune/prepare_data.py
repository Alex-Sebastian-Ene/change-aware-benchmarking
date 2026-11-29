"""Prepare a run's training data: rows written as plain sentences, with subjects the config
leaves out and every copy of an MMLU-Pro test question dropped (CPU, about a minute).

A dataset without a validation split gets one held out from its training rows
(`validation_holdout` in the config, whole groups such as rewrites of one problem kept
together), and `max_examples` samples the training rows down, so runs on different
subjects can take the same number of steps.

    python scripts/finetune/prepare_data.py \
        --config configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml \
        --out /scratch/$USER/finetune/data/medmcqa

Writes train.parquet and validation.parquet (id, subject, prompt, target), overlap.csv (each
dropped copy beside the MMLU-Pro question it matches, to read through) and prepare.json
(counts and revisions). Runs on the login node: it downloads the pinned dataset if needed.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from cabench.ablation_scoring import MMLU_PRO_SHA, load_mmlu_pro
from cabench.finetune import ADAPTERS, hold_out, load_source, overlapping


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    data = yaml.safe_load(a.config.read_text())["data"]
    splits = load_source(data["repo"], data["sha"], ADAPTERS[data["adapter"]])
    test = load_mmlu_pro("test")
    drop = set(data.get("drop_subjects", []))

    a.out.mkdir(parents=True, exist_ok=True)
    counts, copies, final = {}, [], {}
    for split, rows in splits.items():
        kept = rows[~rows.subject.isin(drop)]
        flags = overlapping(kept, test).assign(split=split, item_question=None)
        bad = set(kept.group[kept.id.isin(set(flags.id))])
        if (kept.group != kept.id).any():
            # Groups are original problems that rows rewrite (MetaMathQA): check the originals
            # too, since a rephrased copy can slip past the wording check.
            originals = kept.drop_duplicates("group")
            originals = pd.DataFrame({"id": originals.group, "question": originals.group,
                                      "options": [[]] * len(originals)})
            group_flags = overlapping(originals, test)
            bad |= set(group_flags.id)
            flags = pd.concat([flags, group_flags.assign(
                split=split, reason="original " + group_flags.reason,
                item_question=group_flags.id)], ignore_index=True)
        copies.append(flags)
        final[split] = kept[~kept.group.isin(bad)]
        counts[split] = {"source": len(rows), "dropped_subjects": len(rows) - len(kept),
                         "dropped_copies": len(kept) - len(final[split])}
        print(f"{split}: {len(rows)} rows, {counts[split]['dropped_subjects']} in dropped "
              f"subjects, {counts[split]['dropped_copies']} copies of MMLU-Pro questions or "
              f"rewrites of one")
    if "validation" not in final:
        if not data.get("validation_holdout"):
            raise SystemExit("the dataset has no validation split; set data.validation_holdout")
        final["train"], final["validation"] = hold_out(final["train"],
                                                       data["validation_holdout"])
        counts["validation"] = {"held_out_from_train": len(final["validation"]),
                                "groups": final["validation"].group.nunique()}
    if data.get("max_examples") and len(final["train"]) > data["max_examples"]:
        counts["train"]["before_sampling"] = len(final["train"])
        final["train"] = final["train"].sample(n=data["max_examples"], random_state=0)
    for split, rows in final.items():
        rows[["id", "subject", "prompt", "target"]].to_parquet(a.out / f"{split}.parquet",
                                                               index=False)
        counts[split]["kept"] = len(rows)
        print(f"{split}: {len(rows)} written")

    copies = pd.concat(copies, ignore_index=True)
    source = pd.concat(splits.values()).drop_duplicates("id").set_index("id").question
    copies["item_question"] = copies.item_question.fillna(copies.id.map(source))
    copies["mmlu_pro_question"] = copies.question_id.map(test.set_index("question_id").question)
    copies["mmlu_pro_category"] = copies.question_id.map(test.set_index("question_id").category)
    copies.to_csv(a.out / "overlap.csv", index=False)
    if len(copies):
        print(copies.groupby(["reason", "mmlu_pro_category"]).size().to_string())
    (a.out / "prepare.json").write_text(json.dumps({
        "dataset": data["repo"], "dataset_sha": data["sha"], "adapter": data["adapter"],
        "drop_subjects": sorted(drop), "validation_holdout": data.get("validation_holdout"),
        "max_examples": data.get("max_examples"), "mmlu_pro_sha": MMLU_PRO_SHA,
        "splits": counts,
    }, indent=2))


if __name__ == "__main__":
    main()
