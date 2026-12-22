"""Accuracy on the targeting questions as units are zeroed, per subject and dose (GPU).

Runs every variant a config describes in memory, plus the unablated model, and writes a
table: nothing is saved as a model. Use it to see where damage starts before choosing
the doses to write and evaluate in full.

    python scripts/ablation/pilot.py --config configs/ablation/qwen2.5-0.5b-pilot.yaml \
        --scores /scratch/$USER/ablation/scores/qwen2.5-0.5b/scores.parquet \
        --out /scratch/$USER/ablation/pilot/qwen2.5-0.5b [--limit 300]
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml
from transformers import AutoTokenizer

from cabench.ablation import Layout, base_snapshot, plan, select_units
from cabench.ablation_scoring import (
    LETTERS,
    TARGETING_CSV,
    ablated,
    answers,
    load_mmlu_pro,
    load_model,
    peak_rss_gib,
    prepare_questions,
    targeting_docs,
)


def summarise(result: pd.DataFrame, base: pd.Series, **labels) -> list[dict]:
    """Accuracy per subject, plus two checks on how answers moved.

    top_letter_share: share of questions given the most common letter. Near 1 means the
    ablation made the model favour one letter, which lowers accuracy without any forgetting.
    changed: share of questions whose answer differs from the unablated model's.
    """
    result = result.assign(changed=result.question_id.map(base).ne(result.pred))

    def row(category, g):
        share = g.pred.value_counts(normalize=True)
        return {**labels, "category": category, "accuracy": g.correct.mean(), "n": len(g),
                "top_letter": LETTERS[int(share.index[0])],
                "top_letter_share": round(float(share.iloc[0]), 3),
                "changed": round(float(g.changed.mean()), 3)}

    return [row("all", result)] + [row(c, g) for c, g in result.groupby("category")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--scores", type=Path, help="scores.parquet; needed for targeted groups")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targeting", type=Path, default=Path(TARGETING_CSV))
    p.add_argument("--limit", type=int, default=None, help="random subset of questions")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    config = yaml.safe_load(a.config.read_text())
    base = config["base"]
    model_dir = base_snapshot(base["repo"], base["sha"])
    layout = Layout.from_dir(model_dir)
    scores = pd.read_parquet(a.scores) if a.scores else None
    questions = prepare_questions(AutoTokenizer.from_pretrained(model_dir),
                                  targeting_docs(a.targeting, a.limit),
                                  load_mmlu_pro("validation").to_dict("records"))
    model = load_model(model_dir, a.device)

    start = time.time()
    base_result = answers(model, questions, a.device)
    base_pred = base_result.set_index("question_id").pred
    rows = summarise(base_result, base_pred, variant="base", unit="", selection="", target="",
                     dose=0.0, seed=None, n_units=0)
    for spec in plan(config):
        ids = select_units(spec, layout, scores)
        with ablated(model, layout, spec.unit, ids):
            result = answers(model, questions, a.device)
        rows += summarise(result, base_pred, variant=spec.name, unit=spec.unit,
                          selection=spec.selection, target=spec.target or "", dose=spec.dose,
                          seed=spec.seed, n_units=len(ids))
        print(f"{spec.name}: {len(ids)} units, accuracy {result.correct.mean():.3f}, "
              f"{time.time() - start:.0f} s", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(a.out / "dose_curve.csv", index=False)
    n_runs = len(plan(config)) + 1
    (a.out / "run.json").write_text(json.dumps({
        "base": base, "questions": len(questions), "runs": n_runs,
        "seconds": round(time.time() - start, 1),
        "seconds_per_question": round((time.time() - start) / (n_runs * len(questions)), 4),
        "peak_rss_gib": peak_rss_gib(),
    }, indent=2))
    print(table[table.category == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
