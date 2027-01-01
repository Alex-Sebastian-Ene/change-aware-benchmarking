"""Fine-tune a base model on prepared data, saving checkpoints (GPU).

    python scripts/finetune/train.py --config configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml \
        --data /scratch/$USER/finetune/data/medmcqa --out /scratch/$USER/finetune/runs \
        [--max-steps 60] [--resume] [--stop-after MINUTES]

Writes <out>/<name>/:
- one folder per checkpoint, <name>-step<k>/model plus finetune.json (the full weights, or
  for a LoRA run the adapter and the base it belongs to);
- lineage.csv, with each checkpoint's parent, step and model_id;
- log.csv, with the loss and learning rate at each step;
- run.json, with speed, peak memory and the validation loss at each checkpoint, written when
  the run completes.

`train.method` in the config picks what trains: `full` (every weight, the default), `lora`
or `qlora` (adapters on a frozen base, cabench.finetune.attach_lora). A config with `gpus: 2`
splits the model's layers across two GPUs (cabench.finetune.split_across).

A finished run is never overwritten. A run that stopped can be continued with --resume:
the state saved at each checkpoint, every --state-every minutes and when --stop-after runs
out (cabench.finetune.save_state) holds the trainable weights, the optimizer and the
progress. --resume on a run that hasn't started starts it, and on a finished one does
nothing, so a chain of jobs can all run the same command; each stops itself cleanly before
its time limit with --stop-after. The saved state is deleted when the run completes.
--max-steps stops early for a timing run but keeps the full run's learning-rate schedule;
give a timing run its own --out.
"""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from cabench.ablation import (
    append_lineage,
    base_snapshot,
    load_tokenizer,
    weight_specs,
    write_weights,
)
from cabench.ablation_scoring import peak_rss_gib
from cabench.finetune import (
    FT_LINEAGE_COLUMNS,
    Settings,
    attach_lora,
    checkpoint_steps,
    checkpoint_tensors,
    clear_state,
    encode_all,
    load_state,
    mean_loss,
    place,
    plan_steps,
    save_state,
    train,
    write_adapter,
)


def load_for_training(model_dir, device, settings: Settings):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_dir)
    for name in vars(config):
        if name.endswith("_dropout"):  # Granite comes with one at 0.1, Seed-OSS with two
            setattr(config, name, 0.0)
    if settings.method == "qlora":
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, config=config, dtype=torch.bfloat16, quantization_config=quant,
            device_map={"": device.index or 0})
    else:
        # A full run trains float32 copies of the weights. Loading them in the dtype they are
        # stored in (bfloat16 for Qwen, float16 for phi-2, float32 for OLMo-2) and converting
        # on the GPU keeps them exact; going through bfloat16 would round the last two. LoRA
        # freezes the base in bfloat16, the dtype every model is scored in.
        dtype = "auto" if settings.method == "full" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_dir, config=config, dtype=dtype)
        layers = place(model, device, settings.gpus)
        if layers:
            print(f"layers on each GPU: {layers}", flush=True)
        if settings.method == "full":
            model = model.float()  # float32 weights to train, bfloat16 compute on the GPU
    if settings.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if settings.method != "full":
        model = attach_lora(model, settings)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{settings.method}: {trainable:,} adapter weights train, rank "
              f"{settings.lora_rank}, on {', '.join(settings.lora_targets)}", flush=True)
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="folder from prepare_data.py")
    p.add_argument("--out", type=Path, required=True, help="folder that holds the runs")
    p.add_argument("--max-steps", type=int, help="stop after this many steps (timing run)")
    p.add_argument("--limit", type=int, help="train on a random subset of this many examples")
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true",
                   help="continue the run from its saved state (start it if it hasn't begun)")
    p.add_argument("--stop-after", type=float, metavar="MINUTES",
                   help="save the state and stop once this long has passed since the start")
    p.add_argument("--state-every", type=float, default=60, metavar="MINUTES",
                   help="also save the state this often, besides at each checkpoint")
    a = p.parse_args()
    started = time.time()
    deadline = started + 60 * a.stop_after if a.stop_after else None

    import torch

    config = yaml.safe_load(a.config.read_text())
    settings = Settings.from_config(config)
    base, data = config["base"], config["data"]
    prepared = json.loads((a.data / "prepare.json").read_text())
    if (prepared["dataset"], prepared["dataset_sha"]) != (data["repo"], data["sha"]):
        raise SystemExit(f"{a.data} holds {prepared['dataset']}@{prepared['dataset_sha']}, "
                         f"but the config asks for {data['repo']}@{data['sha']}")
    run_dir = a.out / config["name"]
    state_dir = run_dir / "resume"
    recipe = f"{a.config.as_posix()}@{hashlib.sha256(a.config.read_bytes()).hexdigest()[:12]}"
    if (run_dir / "run.json").exists():
        if a.resume:
            print(f"{run_dir} is complete; nothing to do", flush=True)
            return
        raise SystemExit(f"{run_dir} is complete; finished runs are never overwritten")
    begun = run_dir.exists() and any(run_dir.iterdir())
    if begun and not a.resume:
        raise SystemExit(f"{run_dir} exists; continue it with --resume, or give another --out")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(settings.seed)
    # Inputs go to the first GPU; with split layers the others take their share as they run.
    device = torch.device("cuda", 0) if settings.gpus > 1 else torch.device(a.device)
    gpus = [torch.device("cuda", i) for i in range(settings.gpus)] if device.type == "cuda" else []
    model_dir = base_snapshot(base["repo"], base["sha"])
    tokenizer = load_tokenizer(model_dir)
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
    specs = weight_specs(model_dir) if settings.method == "full" else None
    job = os.environ.get("SLURM_JOB_ID")
    if begun:
        resumed = load_state(state_dir, model)
        if resumed is None:
            raise SystemExit(f"{run_dir} has begun but holds no saved state to continue from")
        optimizer_state, progress = resumed
        if (progress["recipe"], progress["max_steps"]) != (recipe, a.max_steps):
            raise SystemExit(f"{run_dir} was started with {progress['recipe']} and --max-steps "
                             f"{progress['max_steps']}, not {recipe} and {a.max_steps}")
        start = progress["step"]
        later = [s for s in save_at
                 if s > start and (run_dir / f"{config['name']}-step{s}").exists()]
        if later:
            raise SystemExit(f"checkpoints after the saved step {start} exist from a job that "
                             f"stopped before saving its state: steps {later}. Remove those "
                             f"folders and their lineage.csv rows, then resume")
        print(f"continuing from step {start} (saved by job {progress['segments'][-1]['job']})",
              flush=True)
    else:
        optimizer_state, start = None, 0
        progress = {"recipe": recipe, "max_steps": a.max_steps, "step": 0, "history": [],
                    "val_losses": {}, "parent": {"repo": base["repo"], "id": base["sha"]},
                    "seconds_training": 0.0, "seconds_saving": 0.0, "peak_gpu_gb_each": [],
                    "peak_rss_gib": None, "segments": []}
        progress["val_losses"]["0"] = round(
            mean_loss(model, val_examples, device, settings.micro_batch_tokens, pad_id), 4)
        print(f"validation loss before training: {progress['val_losses']['0']}", flush=True)
    segment = {"job": job, "from_step": start, "started_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))}
    saves = []  # (step after which it happened, seconds): checkpoints and saved states

    def save(step: int) -> None:
        t0 = time.time()
        val = round(mean_loss(model, val_examples, device, settings.micro_batch_tokens, pad_id),
                    4)
        progress["val_losses"][str(step)] = val
        name = f"{config['name']}-step{step}"
        parent = progress["parent"]
        meta = {"variant": name, "base_repo": base["repo"], "base_sha": base["sha"],
                "parent_repo": parent["repo"], "parent_id": parent["id"], "step": step,
                "examples_seen": step * settings.batch_size, "subject": data["subject"],
                "dataset": data["repo"], "dataset_sha": data["sha"], "seed": settings.seed,
                "recipe": recipe, "method": settings.method, "val_loss": val}
        if settings.method == "full":
            record = write_weights(model_dir, run_dir / name, checkpoint_tensors(model, specs),
                                   meta)
        else:
            record = write_adapter(model, base["repo"], base["sha"], run_dir / name, meta)
        append_lineage(run_dir / "lineage.csv",
                       {**record, "model_repo": f"finetune/{name}",
                        "path": str(run_dir / name / "model")}, columns=FT_LINEAGE_COLUMNS)
        progress["parent"] = {"repo": f"finetune/{name}", "id": record["model_id"]}
        saves.append((step, time.time() - t0))
        print(f"{name}: validation loss {val}, model_id {record['model_id']}, "
              f"saved in {time.time() - t0:.0f} s", flush=True)

    def summarise(rows: list, saving: float = 0.0) -> dict:
        """Progress up to the last of this job's `rows`: the earlier segments' plus this
        one's, counting `saving` seconds of a save still being written."""
        step = rows[-1]["step"]
        prior = progress["history"]
        tokens0 = prior[-1]["tokens"] if prior else 0
        wall0 = progress["seconds_training"] + progress["seconds_saving"]
        # A row's time includes the saves made after earlier steps, not those after its own.
        training = rows[-1]["seconds"] - sum(s for at, s in saves if at < step)
        peaks = [round(torch.cuda.max_memory_allocated(g) / 1e9, 2) for g in gpus]
        earlier = progress["peak_gpu_gb_each"] or [0.0] * len(peaks)
        rss = [x for x in (progress["peak_rss_gib"], peak_rss_gib()) if x is not None]
        return {**progress, "step": step,
                "history": prior + [{**r, "tokens": r["tokens"] + tokens0,
                                     "seconds": round(r["seconds"] + wall0, 2)} for r in rows],
                "seconds_training": round(progress["seconds_training"] + training, 1),
                "seconds_saving": round(progress["seconds_saving"]
                                        + sum(s for _, s in saves) + saving, 1),
                "peak_gpu_gb_each": [max(x, y) for x, y in zip(earlier, peaks, strict=True)],
                "peak_rss_gib": max(rss) if rss else None,
                "segments": progress["segments"] + [{**segment, "to_step": step}]}

    def snapshot(step: int, optimizer, rows: list) -> None:
        t0 = time.time()
        # The state a stopped job leaves is its last, so it counts its own writing.
        save_state(state_dir, model, optimizer, lambda seconds: summarise(rows, seconds))
        saves.append((step, time.time() - t0))
        print(f"state saved after step {step} in {time.time() - t0:.0f} s", flush=True)

    for gpu in gpus:
        torch.cuda.reset_peak_memory_stats(gpu)
    history = train(model, examples, run_steps, settings, device, pad_id, total=total,
                    on_checkpoint=save, checkpoint_at=save_at, start=start,
                    optimizer_state=optimizer_state, on_state=snapshot,
                    state_every=60 * a.state_every, deadline=deadline)
    last = history[-1]["step"]
    if last < len(run_steps):
        print(f"stopped after step {last} of {len(run_steps)} with its state saved; run the "
              f"same command with --resume to continue", flush=True)
        return
    done = summarise(history)
    pd.DataFrame(done["history"]).to_csv(run_dir / "log.csv", index=False)
    peaks = done["peak_gpu_gb_each"]
    summary = {
        "name": config["name"], "base": base, "data": data, "settings": asdict(settings),
        "examples": len(examples), "dropped_no_answer": no_answer, "steps_total": total,
        "steps_run": len(run_steps), "checkpoints": save_at,
        "validation_loss": {int(k): v for k, v in done["val_losses"].items()},
        "seconds": round(done["seconds_training"] + done["seconds_saving"], 1),
        "seconds_saving": done["seconds_saving"],
        "seconds_per_step": round(done["seconds_training"] / len(run_steps), 3),
        "tokens_per_second": round(done["history"][-1]["tokens"]
                                   / max(done["seconds_training"], 1e-9)),
        "peak_gpu_gb": max(peaks) if peaks else None,
        "peak_gpu_gb_each": peaks if len(peaks) > 1 else None,
        "peak_rss_gib": done["peak_rss_gib"],
        "segments": done["segments"],
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2))
    clear_state(state_dir)
    print(json.dumps({k: summary[k] for k in ("steps_run", "seconds", "seconds_per_step",
                                              "tokens_per_second", "peak_gpu_gb",
                                              "peak_gpu_gb_each", "peak_rss_gib",
                                              "validation_loss")}))


if __name__ == "__main__":
    main()
