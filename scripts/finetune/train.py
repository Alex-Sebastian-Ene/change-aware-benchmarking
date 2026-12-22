"""Fine-tune every weight of a base model on prepared data, saving checkpoints (GPU).

    python scripts/finetune/train.py --config configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml \
        --data /scratch/$USER/finetune/data/medmcqa --out /scratch/$USER/finetune/runs \
        [--max-steps 60]

Writes <out>/<name>/:
- one folder per checkpoint, <name>-step<k>/model plus finetune.json;
- lineage.csv, with each checkpoint's parent, step and model_id;
- log.csv, with the loss and learning rate at each step;
- run.json, with speed, peak memory and the validation loss at each checkpoint.

A run is never resumed or overwritten. --max-steps stops early for a timing run but keeps
the full run's learning-rate schedule; give a timing run its own --out. A config with
`gpus: 2` splits the model's layers across two GPUs (cabench.finetune.split_across).
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from cabench.ablation import append_lineage, base_snapshot, weight_specs, write_weights
from cabench.ablation_scoring import peak_rss_gib
from cabench.finetune import (
    FT_LINEAGE_COLUMNS,
    Settings,
    checkpoint_steps,
    checkpoint_tensors,
    encode_all,
    mean_loss,
    plan_steps,
    split_across,
    train,
)


def load_for_training(model_dir, device, settings: Settings):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    if settings.gpus > 1:
        if torch.cuda.device_count() < settings.gpus:
            raise SystemExit(f"the config splits the model across {settings.gpus} GPUs, but "
                             f"{torch.cuda.device_count()} are visible")
        layers = split_across(model, [torch.device("cuda", i) for i in range(settings.gpus)])
        print(f"layers on each GPU: {layers}", flush=True)
        model = model.float()
    else:
        model = model.to(device).float()  # float32 weights to train, bfloat16 compute on the GPU
    if settings.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="folder from prepare_data.py")
    p.add_argument("--out", type=Path, required=True, help="folder that holds the runs")
    p.add_argument("--max-steps", type=int, help="stop after this many steps (timing run)")
    p.add_argument("--limit", type=int, help="train on a random subset of this many examples")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    import torch
    from transformers import AutoTokenizer

    config = yaml.safe_load(a.config.read_text())
    settings = Settings.from_config(config)
    base, data = config["base"], config["data"]
    prepared = json.loads((a.data / "prepare.json").read_text())
    if (prepared["dataset"], prepared["dataset_sha"]) != (data["repo"], data["sha"]):
        raise SystemExit(f"{a.data} holds {prepared['dataset']}@{prepared['dataset_sha']}, "
                         f"but the config asks for {data['repo']}@{data['sha']}")
    run_dir = a.out / config["name"]
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} exists; runs are never resumed or overwritten")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(settings.seed)
    # Inputs go to the first GPU; with split layers the others take their share as they run.
    device = torch.device("cuda", 0) if settings.gpus > 1 else torch.device(a.device)
    gpus = [torch.device("cuda", i) for i in range(settings.gpus)] if device.type == "cuda" else []
    model_dir = base_snapshot(base["repo"], base["sha"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tokenizer.pad_token_id
    pad_id = tokenizer.eos_token_id if pad_id is None else pad_id

    rows = pd.read_parquet(a.data / "train.parquet")
    if a.limit:
        rows = rows.sample(n=min(a.limit, len(rows)), random_state=settings.seed)
    examples, no_answer = encode_all(tokenizer, rows.prompt, rows.target, settings.max_tokens)
    val_rows = pd.read_parquet(a.data / "validation.parquet")
    val_rows = val_rows.sample(n=min(settings.validation_examples, len(val_rows)),
                               random_state=0)
    val_examples, _ = encode_all(tokenizer, val_rows.prompt, val_rows.target,
                                 settings.max_tokens)
    steps = plan_steps(len(examples), settings.batch_size, settings.seed)
    total = len(steps)
    run_steps = steps[:a.max_steps] if a.max_steps else steps
    save_at = [s for s in checkpoint_steps(config["checkpoints"], total) if s <= len(run_steps)]
    lengths = [len(e.input_ids) for e in examples]
    print(f"{len(examples)} examples ({no_answer} dropped: no answer token within "
          f"{settings.max_tokens}); tokens per example: mean {sum(lengths) / len(lengths):.0f}, "
          f"max {max(lengths)}; {total} steps of {settings.batch_size}, running "
          f"{len(run_steps)}; checkpoints after steps {save_at}", flush=True)

    model = load_for_training(model_dir, device, settings)
    specs = weight_specs(model_dir)
    recipe = f"{a.config.as_posix()}@{hashlib.sha256(a.config.read_bytes()).hexdigest()[:12]}"
    val_losses = {0: round(mean_loss(model, val_examples, device, settings.micro_batch_tokens,
                                     pad_id), 4)}
    print(f"validation loss before training: {val_losses[0]}", flush=True)
    parent = {"repo": base["repo"], "id": base["sha"]}
    saving = 0.0

    def save(step: int) -> None:
        nonlocal parent, saving
        t0 = time.time()
        val = round(mean_loss(model, val_examples, device, settings.micro_batch_tokens, pad_id),
                    4)
        val_losses[step] = val
        name = f"{config['name']}-step{step}"
        meta = {"variant": name, "base_repo": base["repo"], "base_sha": base["sha"],
                "parent_repo": parent["repo"], "parent_id": parent["id"], "step": step,
                "examples_seen": step * settings.batch_size, "subject": data["subject"],
                "dataset": data["repo"], "dataset_sha": data["sha"], "seed": settings.seed,
                "recipe": recipe, "val_loss": val}
        record = write_weights(model_dir, run_dir / name, checkpoint_tensors(model, specs), meta)
        append_lineage(run_dir / "lineage.csv",
                       {**record, "model_repo": f"finetune/{name}",
                        "path": str(run_dir / name / "model")}, columns=FT_LINEAGE_COLUMNS)
        parent = {"repo": f"finetune/{name}", "id": record["model_id"]}
        saving += time.time() - t0
        print(f"{name}: validation loss {val}, model_id {record['model_id']}, "
              f"saved in {time.time() - t0:.0f} s", flush=True)

    for gpu in gpus:
        torch.cuda.reset_peak_memory_stats(gpu)
    start = time.time()
    history = train(model, examples, run_steps, settings, device, pad_id, total=total,
                    on_checkpoint=save, checkpoint_at=save_at)
    seconds = time.time() - start
    pd.DataFrame(history).to_csv(run_dir / "log.csv", index=False)
    peaks = [round(torch.cuda.max_memory_allocated(gpu) / 1e9, 2) for gpu in gpus]
    summary = {
        "name": config["name"], "base": base, "data": data, "settings": asdict(settings),
        "examples": len(examples), "dropped_no_answer": no_answer, "steps_total": total,
        "steps_run": len(run_steps), "checkpoints": save_at, "validation_loss": val_losses,
        "seconds": round(seconds, 1), "seconds_saving": round(saving, 1),
        "seconds_per_step": round((seconds - saving) / len(run_steps), 3),
        "tokens_per_second": round(history[-1]["tokens"] / max(seconds - saving, 1e-9)),
        "peak_gpu_gb": max(peaks) if peaks else None,
        "peak_gpu_gb_each": peaks if len(peaks) > 1 else None,
        "peak_rss_gib": peak_rss_gib(),
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("steps_run", "seconds", "seconds_per_step",
                                              "tokens_per_second", "peak_gpu_gb",
                                              "peak_gpu_gb_each", "peak_rss_gib",
                                              "validation_loss")}))


if __name__ == "__main__":
    main()
