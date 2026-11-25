"""Score every head and neuron per MMLU-Pro subject on the targeting questions (GPU).

Writes to --out:
  scores.parquet  one row per (unit, unit_id, category): mean attribution, the estimated
                  rise in the answer loss when that unit is zeroed
  answers.csv     the base model's answer to each targeting question
  run.json        counts, accuracy, seconds per question and peak GPU memory, to size
                  the next jobs from

    python scripts/ablation/score_units.py --config configs/ablation/qwen2.5-1.5b.yaml \
        --out /scratch/$USER/ablation/scores/qwen2.5-1.5b [--limit 20]
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

from cabench.ablation import UNITS, Layout, base_snapshot
from cabench.ablation_scoring import (
    TARGETING_CSV,
    answers,
    attribution,
    load_mmlu_pro,
    load_model,
    peak_rss_gib,
    prepare_questions,
    targeting_docs,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True, help="ablation config (base model)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targeting", type=Path, default=Path(TARGETING_CSV))
    p.add_argument("--limit", type=int, default=None, help="random subset (smoke runs)")
    p.add_argument("--units", nargs="+", default=list(UNITS), choices=UNITS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-every", type=int, default=100)
    a = p.parse_args()

    base = yaml.safe_load(a.config.read_text())["base"]
    model_dir = base_snapshot(base["repo"], base["sha"])
    layout = Layout.from_dir(model_dir)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    questions = prepare_questions(tokenizer, targeting_docs(a.targeting, a.limit),
                                  load_mmlu_pro("validation").to_dict("records"))
    model = load_model(model_dir, a.device)
    t1 = time.time()
    base_answers = answers(model, questions, a.device, a.log_every)
    t2 = time.time()
    scores = attribution(model, questions, layout, a.device, a.units, a.log_every)
    t3 = time.time()

    a.out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(a.out / "scores.parquet", index=False)
    base_answers.to_csv(a.out / "answers.csv", index=False)
    n = len(questions)
    run = {
        "base": base, "layout": layout.__dict__, "units": a.units, "questions": n,
        "limit": a.limit, "max_prompt_tokens": max(len(q.input_ids) for q in questions),
        "accuracy": float(base_answers.correct.mean()),
        "accuracy_by_category": base_answers.groupby("category").correct.mean().round(4).to_dict(),
        "seconds": {"load": round(t1 - t0, 1), "answers": round(t2 - t1, 1),
                    "attribution": round(t3 - t2, 1)},
        "seconds_per_question": {"answers": round((t2 - t1) / n, 4),
                                 "attribution": round((t3 - t2) / n, 4)},
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available() else None,
        "peak_rss_gib": peak_rss_gib(),
    }
    (a.out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps({k: run[k] for k in ("questions", "accuracy", "seconds_per_question",
                                          "peak_gpu_gb", "peak_rss_gib", "max_prompt_tokens")}))


if __name__ == "__main__":
    main()
