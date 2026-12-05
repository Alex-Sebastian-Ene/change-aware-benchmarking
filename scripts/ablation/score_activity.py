"""Measure every MLP neuron's activity per MMLU-Pro subject on the targeting questions (GPU).

    python scripts/ablation/score_activity.py --config configs/ablation/testbed.yaml \
        --base qwen2.5-1.5b --out /scratch/$USER/ablation/scores/qwen2.5-1.5b/activity.parquet

One forward pass per targeting question (the same 1,807 questions and prompts as
score_units.py). For each neuron and subject, `activity` is the mean over the subject's
questions of the size of the neuron's output (|activation| times the norm of its down_proj
column), averaged over the question's own tokens after the shared worked examples
(cabench.ablation_scoring.neuron_activity). Targeted test-bed ladders with select "activity"
or "activity-margin" rank neurons by it (cabench.testbed.activity_scores). The model is loaded
as testbed_score.py loads it, with the base's `dtype` and `tokenizer` if its config entry
gives them. The file at --out is what the config's `activity` path reads: a smoke run
(--limit) belongs elsewhere, and a ladder already scored stops if its unit order changes.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

from cabench.ablation import Layout, base_snapshot
from cabench.ablation_scoring import (
    TARGETING_CSV,
    load_mmlu_pro,
    load_model,
    neuron_activity,
    peak_rss_gib,
    prepare_questions,
    shared_prefix,
    targeting_docs,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True, help="test-bed config")
    p.add_argument("--base", required=True, help="base model key in the config")
    p.add_argument("--out", type=Path, required=True, help="parquet file to write")
    p.add_argument("--targeting", type=Path, default=Path(TARGETING_CSV))
    p.add_argument("--limit", type=int, default=None, help="random subset (smoke runs)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    base = yaml.safe_load(a.config.read_text())["bases"][a.base]
    model_dir = base_snapshot(base["repo"], base["sha"])
    layout = Layout.from_dir(model_dir)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(base.get("tokenizer", model_dir))
    questions = prepare_questions(tokenizer, targeting_docs(a.targeting, a.limit),
                                  load_mmlu_pro("validation").to_dict("records"))
    shared = shared_prefix(questions)
    model = load_model(model_dir, a.device, base.get("dtype", "bfloat16"))
    t1 = time.time()
    activity = neuron_activity(model, questions, layout, a.device, shared, log_every=200)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    activity.to_parquet(a.out, index=False)
    print(json.dumps({
        "base": a.base, "questions": len(questions), "shared_tokens": shared,
        "categories": int(activity.category.nunique()),
        "seconds": {"load": round(t1 - t0, 1), "activity": round(time.time() - t1, 1)},
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available() else None,
        "peak_rss_gib": peak_rss_gib()}), flush=True)


if __name__ == "__main__":
    main()
