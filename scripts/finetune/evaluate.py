"""Score models on MMLU-Pro by subject, medical sets and other benchmarks (cabench.evaluation),
one file per model and set (GPU).

    python scripts/finetune/evaluate.py --out /scratch/$USER/evals \
        --base configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml \
        --lineage /scratch/$USER/finetune/runs/qwen2.5-1.5b-health-medmcqa/lineage.csv \
        --sets mmlu_pro,mmlu,medmcqa,medqa,pubmedqa --formats exam,training

Models come from --base (a fine-tuning config's pinned base model) and --lineage (every
checkpoint or ablation copy in a lineage table), in the order given. For each model it writes
into <out>/<model>/:
- <set>-<format>.parquet, one row per question: its subject and topic, the right option, the
  model's option and each option's log-likelihood (for GSM8K, gsm8k-generate.parquet with the
  reply and the number taken from it);
- <set>-<format>.json, with the accuracy, timing and peak memory;
- model.json, with where the model came from.

A finished file is never rewritten, so a stopped job can be resubmitted and carries on; a file
appears under its name only when complete. --exclude-targeting leaves out the MMLU-Pro
questions used to pick ablated units (configs/ablation/mmlu_pro_targeting.csv). --limit,
--check-reuse and --show-prompts are for smoke runs: give those their own --out.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from cabench.ablation import base_snapshot
from cabench.ablation_scoring import TARGETING_CSV, load_model, model_files_dir, peak_rss_gib
from cabench.evaluation import (
    LOADERS,
    encode_training,
    evaluate_exam,
    evaluate_gsm8k,
    evaluate_training,
    gsm8k_questions,
)


def model_list(bases: list[str], lineages: list[str]) -> list[dict]:
    """The models to score: each config's base model, then each lineage table's rows."""
    models = []
    for config in bases:
        base = yaml.safe_load(Path(config).read_text())["base"]
        models.append({"key": base["repo"].split("/")[-1].lower() + "-base",
                       "path": str(base_snapshot(base["repo"], base["sha"])),
                       "repo": base["repo"], "revision": base["sha"]})
    for table in lineages:
        for row in pd.read_csv(table).to_dict("records"):
            row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
            models.append({"key": row["variant"], "path": row["path"],
                           "repo": row["model_repo"], "revision": row["model_id"],
                           "lineage": str(table), "lineage_row": row})
    keys = [m["key"] for m in models]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise SystemExit(f"models listed twice: {twice}")
    missing = [m["key"] for m in models if not Path(m["path"]).is_dir()]
    if missing:
        raise SystemExit(f"no model folder for {missing}")
    return models


def write(df: pd.DataFrame, info: dict, path: Path) -> None:
    """The .json first, then the parquet under a temporary name, renamed when complete."""
    partial = path.with_name(path.name + ".partial")
    df.to_parquet(partial, index=False)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    partial.rename(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", action="append", default=[], help="fine-tuning config")
    p.add_argument("--lineage", action="append", default=[], help="lineage.csv")
    p.add_argument("--sets", default="mmlu_pro,mmlu,medmcqa,medqa,pubmedqa")
    p.add_argument("--formats", default="exam,training")
    p.add_argument("--only", help="comma-separated model names: score just these")
    p.add_argument("--exclude-targeting", action="store_true")
    p.add_argument("--limit", type=int, help="score a random subset of each set (smoke run)")
    p.add_argument("--check-reuse", type=int, default=0,
                   help="also score this many questions per set without reusing the examples")
    p.add_argument("--show-prompts", action="store_true")
    p.add_argument("--log-every", type=int, default=2000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpus", type=int, default=1,
                   help="split each model's layers across this many GPUs (large models)")
    a = p.parse_args()

    import torch
    from transformers import AutoTokenizer

    sets, formats = a.sets.split(","), a.formats.split(",")
    unknown = [s for s in sets if s not in LOADERS and s != "gsm8k"]
    unknown += [f for f in formats if f not in ("exam", "training")]
    if unknown:
        raise SystemExit(f"unknown sets or formats: {unknown}")
    models = model_list(a.base, a.lineage)
    if a.only:
        only = set(a.only.split(","))
        unknown = only - {m["key"] for m in models}
        if unknown:
            raise SystemExit(f"--only names models that aren't listed: {sorted(unknown)}")
        models = [m for m in models if m["key"] in only]
    targeting = (set(pd.read_csv(TARGETING_CSV).question_id.astype(str))
                 if a.exclude_targeting else set())
    loaded = {}

    def question_set(name):
        if name not in loaded:
            loaded[name] = gsm8k_questions() if name == "gsm8k" else LOADERS[name]()
        return loaded[name]

    def subset(rows: pd.DataFrame) -> pd.DataFrame:
        if a.limit and a.limit < len(rows):
            rows = rows.sample(n=a.limit, random_state=0).sort_index()
        return rows

    for m in models:
        folder = a.out / m["key"]
        jobs = [(s, f) for s in sets for f in (["generate"] if s == "gsm8k" else formats)
                if not (folder / f"{s}-{f}.parquet").exists()]
        if not jobs:
            print(f"{m['key']}: all done already", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.json").write_text(json.dumps(m, indent=2, default=str))
        t0 = time.time()
        model = load_model(m["path"], a.device, gpus=a.gpus)
        tokenizer = AutoTokenizer.from_pretrained(model_files_dir(m["path"]))
        print(f"{m['key']}: loaded in {time.time() - t0:.0f} s; to do {jobs}", flush=True)
        for s, f in jobs:
            if (folder / f"{s}-{f}.parquet").exists():  # another job finished it meanwhile
                print(f"{m['key']} {s}-{f}: done meanwhile, skipped", flush=True)
                continue
            if a.device.startswith("cuda"):
                for gpu in range(a.gpus):
                    torch.cuda.reset_peak_memory_stats(gpu)
            start, extra = time.time(), {}
            if s == "gsm8k":
                rows, shots = question_set(s)
                df = evaluate_gsm8k(model, tokenizer, subset(rows), shots, a.device,
                                    log_every=a.log_every // 10)
            else:
                qs = question_set(s)
                rows = qs.rows if f == "exam" else qs.medical()
                if s == "mmlu_pro" and targeting:
                    rows = rows[~rows.question_id.isin(targeting)]
                rows = subset(rows)
                if a.show_prompts:
                    r = rows.iloc[0].to_dict()
                    if f == "exam":
                        shown = qs.exam_prompt(r) + " | ".join(qs.exam_choices(r))
                    else:
                        ctx, conts, _ = encode_training(tokenizer, r)
                        shown = tokenizer.decode(ctx) + " | ".join(tokenizer.decode(c)
                                                                    for c in conts)
                    print(f"--- {s} {f} prompt, then the options\n{shown}\n---", flush=True)
                if f == "exam":
                    df, extra = evaluate_exam(model, tokenizer, qs, rows, a.device,
                                              a.log_every, a.check_reuse)
                else:
                    df = evaluate_training(model, tokenizer, s, rows, a.device, a.log_every)
            seconds = time.time() - start
            info = {"model": m["key"], "set": s, "format": f, "questions": len(df),
                    "accuracy": round(float(df.correct.mean()), 4),
                    "seconds": round(seconds, 1),
                    "seconds_per_question": round(seconds / max(len(df), 1), 4),
                    "peak_gpu_gb": (max(round(torch.cuda.max_memory_allocated(g) / 1e9, 2)
                                        for g in range(a.gpus))
                                    if a.device.startswith("cuda") else None),
                    "gpus": a.gpus,
                    # The GPU model matters: bf16 rounding differs between GPU types and
                    # flips near-tied answers, so compare models scored on the same type.
                    "gpu": (torch.cuda.get_device_name() if a.device.startswith("cuda")
                            else a.device),
                    "peak_rss_gib": peak_rss_gib(),
                    "excluded_targeting": bool(targeting) and s == "mmlu_pro",
                    "limit": a.limit, **extra}
            write(df, info, folder / f"{s}-{f}.parquet")
            print(f"{m['key']} {s}-{f}: accuracy {info['accuracy']:.4f} on {len(df)} "
                  f"questions in {seconds:.0f} s ({info['seconds_per_question']} s each)"
                  + (f"; reuse check {extra}" if extra else ""), flush=True)
        del model
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    print(json.dumps({"peak_rss_gib": peak_rss_gib()}), flush=True)


if __name__ == "__main__":
    main()
