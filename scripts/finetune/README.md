# Fine-tuning: checkpoints along a training run

Trains a base model on one subject's questions and answers, saving checkpoints along the way:
every weight up to 14B, or LoRA adapters on a 4-bit copy of the base (QLoRA) for Qwen2.5-72B. Each checkpoint is a separately tracked model whose parent is the
checkpoint before it. The aim is the plan's "fine-tuning run (forgetting)": a run where the
target subject improves while others may slip, for change detection to measure. Ablation
(`scripts/ablation/`) only makes models worse, so this adds gains and real training
checkpoints. The code is in `src/cabench/finetune.py`, and saving and lineage reuse
`src/cabench/ablation.py`.

## Runs

| Config | Base model | Data | Aim |
|---|---|---|---|
| `qwen2.5-1.5b-health-medmcqa` | Qwen2.5-1.5B | MedMCQA (Apache-2.0), dental left out | improve health |
| `qwen2.5-0.5b-health-medmcqa` | Qwen2.5-0.5B | the same | improve health, smaller model of the same family |
| `smollm2-1.7b-health-medmcqa` | SmolLM2-1.7B (Apache-2.0) | the same | improve health, another family |
| `qwen2.5-1.5b-maths-metamathqa` | Qwen2.5-1.5B | MetaMathQA (MIT), sampled to 173,872 | improve maths, same steps as the health run |
| `qwen2.5-7b-health-medmcqa` | Qwen2.5-7B (Apache-2.0) | MedMCQA, as above | improve health on a model stronger than calibration |
| `olmo2-1b-health-medmcqa` | OLMo-2 1B (Apache-2.0) | the same | improve health, a third family |
| `qwen2.5-3b-health-medmcqa` | Qwen2.5-3B (Qwen Research License) | the same | improve health, between 1.5B and 7B |
| `phi2-2.7b-health-medmcqa` | phi-2 (MIT) | the same | improve health, a fourth family |
| `olmo2-7b-health-medmcqa` | OLMo-2 7B (Apache-2.0) | the same | improve health, a second family at 7B |
| `qwen2.5-14b-health-medmcqa` | Qwen2.5-14B (Apache-2.0) | the same | improve health, the largest model trained in full |
| `qwen2.5-72b-health-medmcqa-qlora` | Qwen2.5-72B (Qwen License) | the same, QLoRA | improve health on the strongest pretrained model |

All configs are in `configs/finetune/`, and every base is pinned to the commit the leaderboard
evaluated. The two OLMo-2 models came out after the leaderboard closed, so they are pinned to
the Hub's main branch on 4 Dec 2026 and our own evaluation gives their base scores. The
runs added in December are under "Larger runs" below.

Qwen2.5-7B tests whether change detection can tell apart models stronger than the ones it
was calibrated on. Its leaderboard MMLU-Pro score (0.437) is above the strength split's cut
over the 333 pretrained models (0.336), but below the cut over all 4,576 models (0.461). It is
the largest model our accounts can train every weight of: see "Two GPUs" below.

Each further run (another base model or another subject) is one config:
- a base model pinned by commit;
- a dataset pinned by revision, with an adapter in `ADAPTERS` that turns its rows into
  training text;
- the MMLU-Pro category it aims at.

## What the model sees

- **Training text.** Plain sentences: the question, then "The correct answer is ...", then the
  explanation if there is one. An opening "Ans. is 'b' i.e.," is removed from explanations.
  There are no lettered options and none of the "Answer:" cue from the MMLU-Pro prompt, so a
  run teaches the subject, not the exam's format.
- **Loss.** Only on the answer and the explanation.
- **Copies of MMLU-Pro questions** are dropped first. A copy either reuses the wording (half of
  its 13-word sequences), or shares half its words and 3 options with one MMLU-Pro question.
  Matching options alone don't count: MMLU-Pro gives each question ten options and reuses
  stock lists (vitamins, brain lobes), which flagged 2,034 MedMCQA questions that weren't
  copies. For MedMCQA the check drops 12 near-copies, such as "In DNA, adenine pairs with"
  with the same options. `overlap.csv` lists each one beside its MMLU-Pro question.
- **Rewrites of a copied problem** are dropped as well. MetaMathQA rewrites GSM8K and MATH
  training problems several ways (rephrased, run backwards), and MMLU-Pro's maths category
  includes MATH problems. So the original problems are checked too, and every rewrite of one
  that matches is dropped. That was 1,249 rows: 644 direct copies, plus all rewrites of 61
  original problems.
- **Validation.** MetaMathQA has no validation split, so 2,029 rows are held out as whole
  groups of rewrites of one problem, so validation never sees a rephrasing of a training
  problem. It is also sampled down to the health run's 173,872 training examples, so both
  runs take the same 2,716 steps.

## Training

- **Optimiser.** AdamW (betas 0.9 and 0.95) on float32 weights, with bfloat16 compute.
- **Schedule.** Linear warm-up, then cosine decay to 10% of the peak learning rate. Gradients
  are clipped at 1, and one pass is made over the data in whole steps.
- **Memory.** Each forward pass holds at most `micro_batch_tokens` tokens, padding included,
  which bounds GPU memory next to the 25 GB of float32 weights, gradients and AdamW state for
  1.5B. Right after the first step, the largest micro-batch the run can meet is passed through
  once without changing anything. So a shortage shows in the first minutes, and a timing run
  measures the true peak.
- **Two GPUs.** Qwen2.5-7B's float32 weights, gradients and AdamW state take about 122 GB,
  more than one 80 GB A100. With `gpus: 2` its layers are split between two
  (`split_across`): the embeddings and the first 14 layers on one, the last 14 layers and the
  output head on the other, about 61 GB each. Each layer moves its inputs to its own GPU.
  Only one GPU computes at a time, so the run does exactly what one GPU with the combined
  memory would: the same steps, micro-batches and optimizer, at single-GPU speed. Sharded
  data-parallel training (FSDP) would use both GPUs at once, but these A100s are linked over
  PCIe, and copying 7B weights and gradients between them on every micro-batch would take
  away much of the gain, so the simpler split was chosen. Gradient checkpointing recomputes
  each layer's activations during the backward pass instead of storing them, which keeps a
  2048-token pass within the rest of each card. With checkpointing on, autocast's cache of
  bfloat16 weight copies is turned off; it would otherwise hold a copy of every weight until
  the forward pass ends. Both change only where and when the arithmetic happens.
- **Checkpoints.** Saved at the configured steps, where `end` means the last step. Each uses
  the base's dtypes, files and tensor names, so it loads like the base, and its weights are
  read back before the folder is published.
- **Validation loss.** Measured on 1,000 held-out examples before training and at each
  checkpoint.
- **Stored dtypes.** A full run loads the base in the dtype it is stored in and converts it
  to float32 on the GPU, so it starts from the stored weights exactly: bfloat16 for Qwen and
  SmolLM2, float16 for phi-2, float32 for OLMo-2. Checkpoints are saved in the same dtype, so
  OLMo-2 checkpoints are float32 (29 GB each for 7B).
- **QLoRA** (`method: qlora`, Qwen2.5-72B). Training every weight of a 72B model would need
  about 1.2 TB of GPU memory. Instead the base is loaded in 4 bits (NF4 with double
  quantisation, bitsandbytes) and frozen, and rank-16 LoRA adapters (peft) on every linear
  layer of every block train in float32: 210M weights, 0.3% of the model. It fits one 80 GB
  A100. The learning rate peaks at 1e-4, usual for LoRA; the batches, schedule shape and
  checkpoints are the health runs'. There is no dropout, so a resumed run repeats an
  unbroken one. `method: lora` does the same with a bfloat16 base.
- **Adapter checkpoints.** A LoRA checkpoint's `model` folder holds only the adapter
  (`adapter_model.safetensors`, 0.84 GB for 72B), peft's `adapter_config.json`, and
  `base.json` naming the base's repository and commit, so its `model_id` covers the base it
  belongs to. To score it, `load_model` loads the bfloat16 base and merges the adapter into
  it. The base and its fine-tunes are then scored the same way and differ only by the
  adapter; the 4-bit rounding used in training is not part of the change measured.
- **Resuming.** `--resume` continues a run that stopped from its saved state: the trainable
  weights in float32, the AdamW state, the random-number states and the progress so far
  (`<run>/resume/`). The state is saved after each checkpoint, every `--state-every` minutes
  (default 60), and when `--stop-after` minutes have passed, after which the job stops
  cleanly. It is written beside the old one and swapped in, so a job killed while saving
  keeps the previous state, and the old one is deleted only once a newer one is in place. Resuming checks the config file's hash and `--max-steps`, and
  refuses if a checkpoint was saved after the state, which happens only when a job dies
  between the two. On the CPU a run stopped and resumed twice ends with the same weights,
  losses and checkpoint fingerprints as one unbroken run. A finished run is never
  overwritten, and `--resume` on it does nothing, so every job of a chain runs the same
  command. A state takes 12 bytes per trainable weight: 177 GB for 14B, 88 GB for 7B, 2.5 GB
  for the 72B adapters. It is deleted when the run completes.

## Steps on Iridis

All commands run from `~/gdp/ablation`, with `S=/scratch/$USER/finetune` and the venv from
`scripts/ablation/README.md`. Make the log folder first if it isn't there
(`mkdir -p /scratch/$USER/ablation_logs`).

**1. Prepare the data on the login node.** This downloads the pinned dataset (88 MB) and
takes about 15 s:

```bash
module load python/3.12.6 && unset PYTHONPATH
PYTHONPATH=src HF_HOME=/scratch/$USER/hf_cache ~/venvs/ablation-venv/bin/python \
  scripts/finetune/prepare_data.py --config configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml \
  --out $S/data/medmcqa
```

Read `overlap.csv` before training.

**2. Timing run on one A100.** 60 steps, including the step-50 checkpoint, in a folder of its
own:

```bash
sbatch -p a100 -A ecsstudents --gres=gpu:1 -c 2 --mem=12G --time=00:15:00 -J finetune \
  --export=ALL,ABL_PYTHON=$HOME/venvs/ablation-venv/bin/python \
  scripts/slurm/ablation.sbatch finetune/train \
  --config configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml --data $S/data/medmcqa \
  --out $S/timing --max-steps 60
```

`run.json` gives seconds per step, tokens per second, peak GPU memory and peak RAM. The log
gives the time to save a checkpoint, and its first line names the GPU and its memory.

Measured on 29 Nov 2026 with 60-step timing runs and 1 CPU. The A100s are 80 GB (PCIe).

| Run | GPU | Seconds per step | Tokens/s | Peak GPU | Peak RAM | Full-run request |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B health | A100 | 1.12 | 7,700 | 38.2 GB | 8.2 GiB | `--mem=11G --time=01:12:00` |
| SmolLM2-1.7B health | A100 | 1.15 | 7,300 | 38.6 GB | 8.5 GiB | `--mem=11500M --time=01:13:00` |
| Qwen2.5-0.5B health | L4 | 1.64 | 5,200 | 15.6 GB | 4.6 GiB | `-p ecsstudents_l4 --mem=6G --time=01:42:00` |
| Qwen2.5-1.5B maths | A100 | 1.62 (full run) | 9,100 | 38.3 GB | 8.6 GiB | `--mem=11G --time=02:10:00` |
| Qwen2.5-7B health | 2 A100s | 4.36 | 2,000 | 63.4 and 65.8 GB | 20.5 GiB | `--gres=gpu:2 --mem=27G --time=04:30:00` |

- **7B.** Its timing run (job 2421769) split the layers 14 and 14. The validation loss fell
  from 2.460 to 2.048 by step 50, and a checkpoint took 65 s to validate, save and read back.
  nvidia-smi showed at most 63 and 71 GiB in use on the two cards, out of 80, so the
  2048-token passes fit. The GPUs averaged 34% and 21% busy, as expected when they take
  turns. Its full run (job 2421795) was submitted before the timing run with `--mem=40G`;
  27G is enough for later runs.

- **Maths.** It had no timing run. Its examples average 231 tokens against 137 for health, so
  its request allowed about 1.8 times as long per step. It took 1.45 times as long, because
  longer examples pad less and fill the GPU better.
- **RAM.** Slurm's sampled figure said 2.8 GB for a run whose real peak was 8.2 GiB, so use
  `peak_rss_gib`.
- **GPU limit.** The `ecsstudents` account allows 2 GPUs and 24 CPUs per user at once, across
  partitions. Further jobs wait with reason `QOSMaxGRESPerUser`.

**3. The full run.** About 2,700 steps of 64 examples. Size the request from the timing run:
time about 1.3 x (seconds per step x steps + 5 saves), memory about 1.3 x peak RAM. Use the
same `sbatch` line with `--out $S/runs` and no `--max-steps`. The 5 checkpoints take about
16 GB and 50 files of scratch for a 1.5B model, about 76 GB for 7B. A 7B job asks for
`--gres=gpu:2`, which is the account's whole GPU allowance, so nothing else of ours runs
beside it.

Full runs on 29-30 Nov 2026, all completed. Validation loss is the mean per answer token on
1,000 held-out examples:

| Run | Job | Wall time | Seconds per step | Validation loss at steps 0, 50, 150, 500, 1500, end |
|---|---|---|---|---|
| Qwen2.5-1.5B health | 2420064 | 54 min | 1.10 | 2.759, 2.363, 2.203, 2.124, 2.052, 2.026 |
| Qwen2.5-1.5B maths | 2420066 | 78 min | 1.62 | 0.507, 0.209, 0.171, 0.169, 0.164, 0.160 |
| SmolLM2-1.7B health | 2420200 | 57 min | 1.17 | 2.587, 2.319, 2.216, 2.158, 2.107, 2.093 |
| Qwen2.5-0.5B health | 2420201 | 78 min | 1.67 | 3.071, 2.668, 2.489, 2.402, 2.315, 2.283 |
| Qwen2.5-7B health | 2421795 | 209 min | 4.42 | 2.460, 2.048, 1.941, 1.904, 1.822, 1.790 |

- **Maths.** The run kept 173,690 examples: 182 had no answer token within 512 tokens. That
  made 2,713 steps, so its last checkpoint is step 2713.
- **7B.** The full run took 4.42 s per step, 1.5% slower than its timing run, and 209 min in
  all against a 4.5-hour limit. Its peaks matched the timing run's: 63.4 and 66.2 GB
  allocated, at most 63 and 72 GiB in nvidia-smi, and 20.6 GiB of RAM. The two GPUs
  averaged 46% and 52% busy, about one GPU's worth of work between them, as expected when
  they take turns.
- **Reruns are not bit-identical on a GPU.** Each timing run's step-50 checkpoint has a
  different `model_id` from its full run's step 50, with validation losses within 0.0004.
  The two runs differ only in where they stop, so the difference comes from the GPU: some
  CUDA kernels in the backward pass add in a varying order. On the CPU the fingerprints
  match (see Checks). A `model_id` therefore names one run's weights, not a recipe.
- **Lineage.** In every `lineage.csv` the first checkpoint's parent is the pinned base model,
  each later checkpoint's parent is the one before it, and each `model_id` matches its
  `finetune.json`.

**4. Evaluate each checkpoint** the same way as an ablation copy:

```bash
scripts/ablation/submit_evals.sh $S/runs/qwen2.5-1.5b-health-medmcqa/lineage.csv \
  configs/harness/mmlu_pro_hf-1dbe94b6372c.yaml <time> <mem> 4
```

The step-0 model is the base model, which is evaluated once for both studies. When
ingesting, `parent_repo` and `step` from `lineage.csv` fill the matrix's `parent_model` and
`checkpoint_step`.

## Larger runs (December 2026)

Five more bases trained in full, and Qwen2.5-72B with QLoRA. More bases mean more lineage
roots, so the pair study has more folds, and 14B and 72B are stronger than every model in
calibration. Their leaderboard MMLU-Pro scores are 0.263 (phi-2), 0.320 (Qwen2.5-3B), 0.525
(14B) and 0.597 (72B); OLMo-2 has none.

Code: check this branch out in `~/gdp/finetune-scale` on Iridis and give jobs
`ABL_REPO=$HOME/gdp/finetune-scale`. Logs and GPU traces are as for the other runs.

**1. Setup, once, on the login node.**

```bash
module load python/3.12.6 && unset PYTHONPATH
~/venvs/ablation-venv/bin/pip install peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.50.2
myquota  # scratch must hold the downloads, checkpoints and saved states below
for c in olmo2-1b qwen2.5-3b phi2-2.7b olmo2-7b qwen2.5-14b; do
  PYTHONPATH=src HF_HOME=/scratch/$USER/hf_cache ~/venvs/ablation-venv/bin/python \
    scripts/ablation/fetch.py --config configs/finetune/$c-health-medmcqa.yaml
done
PYTHONPATH=src HF_HOME=/scratch/$USER/hf_cache ~/venvs/ablation-venv/bin/python \
  scripts/ablation/fetch.py --config configs/finetune/qwen2.5-72b-health-medmcqa-qlora.yaml
```

The downloads total about 220 GB, 145 GB of it for 72B. bitsandbytes must find a CUDA
library that matches torch's (cu130); the QLoRA smoke run below checks it on a GPU.

The 14B run needs four 80 GB cards. Slurm doesn't record the memory of `scavenger_4a100`'s
cards, so look:

```bash
sbatch -N 1 -A student -p scavenger_4a100 --gres=gpu:1 -c 1 --mem=1G -t 00:02:00 \
  -o /scratch/$USER/ablation_logs/gpumem-%j.log \
  --wrap "nvidia-smi --query-gpu=name,memory.total --format=csv"
```

If they are 40 GB, 14B doesn't fit there (it needs about 236 GB): it would need the
optimizer state in CPU memory on 2 A100s, which is not built.

**2. Smoke runs.** These catch problems before the long queue waits. First, QLoRA end to end
on Qwen2.5-0.5B: the 72B config with the base swapped, 60 steps with the step-50 adapter
checkpoint, stopped after its first step and resumed, then the adapter scored:

```bash
mkdir -p $S/smoke
PYTHONPATH=src ~/venvs/ablation-venv/bin/python - <<'PY'
import os, yaml
c = yaml.safe_load(open("configs/finetune/qwen2.5-72b-health-medmcqa-qlora.yaml"))
c["name"] = "smoke-qlora-0.5b"
c["base"] = yaml.safe_load(open("configs/finetune/qwen2.5-0.5b-health-medmcqa.yaml"))["base"]
yaml.safe_dump(c, open(os.path.expandvars("$S/smoke/qlora-0.5b.yaml"), "w"))
PY
export STEP=finetune/train MEM=8G PARTITIONS=l4 TABLE=$S/jobs.tsv \
  ABL_REPO=$HOME/gdp/finetune-scale
ARGS="--config $S/smoke/qlora-0.5b.yaml --data $S/data/medmcqa --out $S/smoke --max-steps 60"
scripts/finetune/eval_jobs.sh submit smoke-qlora 00:15:00 $ARGS --resume --stop-after 0.2
AFTER=<the job id it printed> scripts/finetune/eval_jobs.sh submit smoke-qlora 00:15:00 \
  $ARGS --resume
```

The first job's 12 s are used up by loading, so it stops after its first step, and the
second finishes the run. Check that
`$S/smoke/smoke-qlora-0.5b/run.json` lists two segments, and that `lineage.csv` holds the
step-50 adapter. Then score it and its base on a few questions with `evaluate.py --limit 50`,
as in "Our own evaluation". The time and memory requests are the 0.5B run's with room to spare.

**3. Timing runs.** 60 steps each (20 for 72B, whose adapter saving the smoke run has
checked), in `$S/timing`, with `ABL_REPO=$HOME/gdp/finetune-scale`, `STEP=finetune/train`
and `--data $S/data/medmcqa --out $S/timing --max-steps 60`. The requests are estimates from
the earlier runs, to be replaced by what these measure:

| Run | GPUs | Where | Time | Memory | Estimate it checks |
|---|---|---|---|---|---|
| OLMo-2 1B | 1 | `a100` or `scavenger_4a100` | 20 min | 14G | about 38 GB GPU, like Qwen2.5-1.5B |
| Qwen2.5-3B | 1 | the same | 25 min | 16G | about 71 GB GPU without checkpointing; turn it on if over 75 GB |
| phi-2 | 1 | the same | 20 min | 16G | about 62 GB GPU |
| OLMo-2 7B | 2 | `a100` | 45 min | 40G | about 60 GB on each GPU, like Qwen2.5-7B (measured: 60 and 62 GB, 5.1 s; 11.6 min) |
| Qwen2.5-14B | 4 | `scavenger_4a100` | 60 min | 48G | about 64 GB on each GPU, about 9 s per step |
| Qwen2.5-72B QLoRA | 1 | `a100` | 75 min | 40G | about 50 GB GPU, 60 to 90 s per step (measured: 51 GB, 31 s; 17.5 min) |

Each run's log gives the time to save a checkpoint and, for runs past step 50, the time to
save the state. Use 1 CPU: the earlier runs used one.

**4. Full runs.** Size each from its timing run, as in step 3 of "Steps on Iridis":
time about 1.3 x (seconds per step x 2,716 + saves), memory about 1.3 x peak RAM. Use
`--resume` on every full run, so a pre-empted or stopped job can be sent again
(`eval_jobs.sh resubmit`) and carries on. Expected lengths from the estimates above:

- **1B, 3B, phi-2:** 1 to 2 hours each on one A100, one job each.
- **OLMo-2 7B:** the timing run (6 Dec 2026, job 2495611) took 5.08 s per step on 2 GPUs
  (60 and 62 GB), with 34.1 GiB of RAM; a checkpoint took 93 s to save and the state 71 s.
  So the run is about 4.2 hours: 3.8 of steps and about 20 minutes of validation and
  saving. One `a100` job of 5.5 hours with 45G. `a100` runs one node per user at a time, so
  it waits for any other `a100` job of ours.
- **Qwen2.5-14B:** about 7 hours on `scavenger_4a100` (12-hour limit, pre-emptible) with
  `--resume`. If it is pre-empted, `resubmit` sends it again from its last saved state. Set
  `--state-every` from the timing run's state-saving time: each save writes 177 GB.
- **Qwen2.5-72B QLoRA:** the timing run (4 Dec 2026, job 2496010) took 30.6 s per step after
  the first, at 100% GPU and 52.8 GB, after 2 minutes of start-up, 3 of loading the 4-bit
  base and 2 for the validation pass. So the run is about 23.5 hours: 23.1 of steps, 12
  minutes of validation and a few of saving. That fits one `a100` job (limit 2.5 days):
  31 hours with `--stop-after 1830`, which saves the state 30 minutes before the limit if it
  isn't done. Its RAM reached the 40G it asked for (39.9 GiB); most of that is the pages of
  the 145 GB of weights read while loading, which the kernel can drop, so the job ran to the
  end, but the true need is hidden: ask for 52G. If a longer job won't start, use
  `eval_jobs.sh chain` instead with shorter jobs and `--stop-after` 30 minutes under each.
  The full run (job 2501368) took 24 hours 11 minutes in one job: 31.7 s per step, 51.0 GB
  GPU, and RAM at the 52G cap, again mostly those pages.

**Scratch.** On top of what scratch already holds, the downloads take about 220 GB and the
checkpoints about 390 GB: 148 GB for 14B, 146 GB for OLMo-2 7B (float32), 31 GB for 3B,
28 GB for phi-2, 30 GB for OLMo-2 1B and 4 GB of 72B adapters. A run's saved state needs
twice its size while a new one replaces it: up to 354 GB for 14B and 175 GB for OLMo-2 7B.
So don't run those two at the same time unless `myquota` shows room under the 1,500 GB soft
limit.

**5. Scoring.** As for the other runs (`eval_jobs.sh`, "Our own evaluation"), on one GPU type
for a base and all its checkpoints. Qwen2.5-14B takes 30 GB in bfloat16, more than an L4's
24 GB, so it is scored on 2 L4s (`GPUS=2`, `--gpus 2`). A 72B model takes 145 GB, so its
base and checkpoints are scored on 2 A100s (`PARTITIONS=a100 GPUS=2`, `--gpus 2`). The
adapter is merged as each checkpoint loads. Each layer's weights load straight onto its GPU
(`cabench.finetune.device_map`), so host memory doesn't have to hold the whole model. A smoke
test on 20 questions per set (6 Dec 2026, job 2523621) loaded and merged the step-2716
adapter in 199 s with 24G of RAM, peaked at 74 GB on one A100 and took 0.33 s per MMLU-Pro
exam question (0.19 for MedMCQA). Scaled by the other sets' times relative to those, one
model's full scoring is about 3.4 hours, so ask for 4.5 hours, 24G and 1 CPU per model.

## Our own evaluation

Until the pinned harness can load local checkpoints, `evaluate.py` scores the checkpoints,
their base models and the ablation copies directly (`src/cabench/evaluation.py`). Its numbers
are diagnostic. The official matrix still comes from the pinned harness, and the two can be
compared question by question once it runs.

| Set | Questions | What it shows | Worked examples |
|---|---|---|---|
| MMLU-Pro | 12,032 in 14 subjects; health split into its 8 source topics | gains in health, losses elsewhere | the pinned task's 5 |
| MMLU | 14,042 in 57 subjects | the same on a second benchmark, the one behind the 98 public pairs | 5 per subject (dev) |
| MedMCQA validation | 4,183 in 21 specialties; Dental was left out of training | new questions from the training exams | 5 (train) |
| MedQA (USMLE, 4 options) | 1,273 | medicine from another exam | 5 (dev) |
| PubMedQA (labelled) | 1,000, yes/no/maybe | reading research abstracts | none |
| GSM8K | 1,314 (the first 5 are the examples) | the maths run's own skill | 5 |

Each set is pinned to a dataset revision in `SETS`. Two formats:
- **Exam:** lettered options and "Answer:"; the answer is the most likely letter (lm-eval's
  `acc`). MMLU-Pro's prompt is the pinned task's, word for word.
- **Training:** the fine-tunes' own text, "The correct answer is <option>.", without examples,
  on the medical questions only (MMLU-Pro health, MMLU's 9 medical subjects, MedMCQA, MedQA,
  PubMedQA). The answer is the option with the highest log-likelihood per character. It shows
  whether a model learned the medicine but can't yet show it through letters.

The five worked examples are about 80% of every MMLU-Pro prompt (738 of 933 tokens for Qwen),
so `PrefixReuse` runs them once per model and then only each question's own tokens.
`--check-reuse` compares that with a full pass.

**Copies.** `contamination.py` runs the training data's copy check between every set and the
items the runs trained on, from both sides (each set question against the training items, and
each training item against the set), so it finds every question that copies an item, repeats
included, and gives the same table on every run. `eval_report.py` leaves the flagged questions
out for every model. The counts of 30 Nov 2026 were made from the training side only, which
finds a repeated question once: 278 of MedMCQA's 4,183 validation questions (271 with the same
stem and options) and 2 MMLU questions, none in MedQA, PubMedQA or MMLU-Pro; from MetaMathQA,
1 GSM8K and 4 MMLU questions. Rerun the check, then the report and the package. On the train
split less Dental (close to, but not exactly, what the runs trained on), MedMCQA's count goes
from 279 to 285.

```bash
python scripts/finetune/contamination.py --data $S/data/medmcqa \
  --sets medmcqa,medqa,pubmedqa,mmlu,mmlu_pro --out /scratch/$USER/evals/contamination
sbatch -p ecsstudents_l4 -A ecsstudents --gres=gpu:1 -c 2 --mem=<...> --time=<...> -J evals \
  --export=ALL,ABL_PYTHON=$HOME/venvs/ablation-venv/bin/python \
  scripts/slurm/ablation.sbatch finetune/evaluate --out /scratch/$USER/evals \
  --base configs/finetune/qwen2.5-1.5b-health-medmcqa.yaml \
  --lineage $S/runs/qwen2.5-1.5b-health-medmcqa/lineage.csv
python scripts/finetune/eval_report.py --evals /scratch/$USER/evals \
  --out /scratch/$USER/evals/report
```

A stopped job can be resubmitted: finished files are skipped.

`eval_report.py --json --leaderboard <csv>` also writes the tables as JSON for the results
page, and `eval_figures.py --report <that folder> --out results/figures/finetune` draws eight
static figures from them (PNG and PDF, each with a title, what it plots and a caption with
the findings): medicine against the exam format over training, MMLU-Pro and MMLU by subject,
MedMCQA by specialty, exam against training format, the maths run, the ablation doses and the
scoring checks. A run that isn't scored yet says so in its panel.

**Confidence per answer.** Every score file keeps each option's log-likelihood (`ll`), so
`confidence.py` turns them into the model's confidence in each answer without touching a GPU
(`src/cabench/confidence.py`): the probability of the picked and of the right option after
renormalising over the options, the margin to the runner-up, the entropy, the Brier score and
the share of probability that went to the options at all. It writes one row per model, set,
format and question (`answers.parquet`) and per model, set and format the accuracy, mean
confidence and expected calibration error over 10 bins (`summary.csv`). It also reads the
ablation test bed's `<model>/<set>.parquet`. Use the exam format: in the training format a
softmax over whole-answer log-likelihoods is nearly always sure of something (ECE about 0.3).
On 4 Dec 2026 our 47 models (353 files, 1.6M answers) took 15 s and 0.4 GB on one CPU, and
the test bed's 802 (19.5M answers) 1:48 and 0.19 GB. Load the Python module in the job, or
pyarrow fails on the compute nodes for want of `libssl.so.3`.

```bash
sbatch -N 1 -A student -p amd_student -c 1 --mem=2G -t 00:20:00 -J confidence \
  --wrap "module load python/3.12.6; PYTHONPATH=src ~/venvs/ablation-venv/bin/python \
  scripts/finetune/confidence.py --scores /scratch/$USER/evals --out /scratch/$USER/evals/confidence"
```

**Which questions get forgotten.** `forgetting_structure.py` (`src/cabench/forgetting.py`)
repeats Jin and Ren's (2025) two analyses on our models. A family is the models made from
one base, as a matrix of models by the questions the base got right. It is filled with flips
(right to wrong), drops in log p(right option) (their loss increase), or drops in the
log-odds of the right option over the best wrong one (`margin`: a question flips when its
drop exceeds the base's margin). First, how much variance an additive model (how much a
model forgets, plus how fragile a question is) and rank 1-5 fits explain, in sample, on 10%
held-out entries, and on a copy with each row shuffled (what fitting noise alone gives).
Second, forecasting a held-out model's flips from its answers to 10, 30 or 100 random seed
questions, held out by author, ladder or run, scored by F1 and average precision against
random, the base's own margin (no other models), question fragility (the other models'
flip rates), low-rank factors and the most similar models.

Results on 4 Dec 2026 (`results/forgetting/`; F1 at 30 seeds, the margin signal unless
the source only has flips):

| Family | Models | Rank-3 R^2, in sample / held out / shuffled | Random | Base margin | Fragility | Low-rank |
|---|---|---|---|---|---|---|
| Public Mistral-7B fine-tunes, MMLU (flips) | 24 | 0.49 / -0.15 / 0.23 | 0.14 | - | 0.52 | 0.51 |
| Public Llama-2-13B fine-tunes, MMLU (flips) | 20 | 0.53 / -0.50 / 0.22 | 0.18 | - | 0.56 | 0.55 |
| Test bed 1.5B ablations, MMLU | 600 | 0.61 / 0.60 / 0.30 | 0.20 | 0.49 | 0.50 | 0.53 |
| Test bed 7B ablations, MMLU-Pro | 200 | 0.61 / 0.58 / 0.35 | 0.22 | 0.49 | 0.51 | 0.53 |
| Our 1.5B checkpoints, MMLU (3 runs) | 15 | 0.92 / 0.87 / 0.48 | 0.10 | 0.40 | 0.57 | 0.59 |
| Our checkpoints from the 1.5B test bed, MMLU | 15 | - | 0.10 | 0.42 | 0.47 | 0.50 |
| Our 7B checkpoints from the 7B test bed, MMLU-Pro | 5 | - | 0.13 | 0.43 | 0.45 | 0.50 |

- Forgetting is low-rank where there are enough models: on the test bed three factors
  explain about 0.6 of the margin drops on held-out entries, against about 0.4 for the
  additive model. For our checkpoints the three factors are largely the three runs. With
  flips alone and 8-24 public fine-tunes, nothing beyond the additive model holds out.
- For forecasting, most of the power is in which questions are fragile: on our models
  question fragility reaches F1 0.44-0.59 with no seeds, and the base's margin alone
  0.32-0.54. Low-rank forecasts beat fragility by 0-0.06 F1 from 30 seeds (0.11 on
  PubMedQA) and by 0.01-0.13 from 100. The held-out health run gains most (MMLU F1 0.63 to
  0.72 at 30 seeds), from its seed twin; the held-out maths run loses with factors from the
  two health runs (0.45 to 0.37) but gains with the test bed's (0.43 to 0.48).
- Ablations forecast fine-tuning: factors from the test bed's damaged copies predict our
  fine-tunes' flips about as well as they predict other damaged copies.
- Drops in log p(right option) forecast flips poorly, mostly worse than the base's margin
  alone, because a flip depends on that margin; the margin signal fixes this.

The test bed and our models ran as one CPU job, 19 min and 3.6 GB on 2 CPUs:

```bash
sbatch -N 1 -A student -p amd_student -c 2 --mem=5G -t 01:30:00 -J forgetting \
  --wrap "module load python/3.12.6; PYTHONPATH=src ~/venvs/ablation-venv/bin/python \
  scripts/finetune/forgetting_structure.py --out /scratch/$USER/forgetting/full \
  --testbed /scratch/$USER/testbed/confidence/answers.parquet \
  --excluded /scratch/$USER/testbed/package/excluded.csv \
  --ours /scratch/$USER/evals/confidence/answers.parquet"
```

The public families ran locally in 11 s with `--efficbench data/processed/efficbench_mmlu
--efficbench-parents data/processed/efficbench_mmlu_parents --lineage
scripts/irt/efficbench_lineage.csv` (the parents and the lineage are on
`feature/fine-tune-pairs`).

**Same GPU type, same questions.** bf16 rounding decides near-tied answers. On the 0.5B and
1.5B bases, scoring 500 MMLU-Pro questions with and without reusing the worked examples'
computation gave different answers to 11% and 6% of them, while the accuracy matched the
leaderboard within 0.2 points. Different GPU types round differently too, and so does a
question whose neighbour in the run changed (PrefixReuse keeps what it shares with the one
before). So every model is scored on the same rows, in the same order, on L4s
(`eval_jobs.sh`'s default partitions), and each result's .json records its GPU. The ablation
copies are scored on all of MMLU-Pro (`--sets mmlu_pro --formats exam`), like their base, and
`eval_report.py` leaves out the 1,807 questions that picked their units.

**Many GPUs at once.** The `ecsstudents` account caps us at 2 GPUs, but under account
`student` only each partition's own limit applies: `l4` (2 GPUs) and `scavenger_l4` (3) have
L4s, and `a100` (2), `scavenger_4a100` (4) and `scavenger_rtxpro6000` (2) other GPU types,
which round differently. Scavenger jobs are cancelled when the owners need the GPU.
`eval_jobs.sh` submits one job per model to whichever L4 partition starts it first, records
it in `/scratch/$USER/evals/jobs.tsv`, and `eval_jobs.sh resubmit` sends again every job that
was cancelled, timed out or failed; it carries on from its finished files:

```bash
scripts/finetune/eval_jobs.sh submit ev-7b-s50 01:20:00 --out /scratch/$USER/evals \
  --lineage $S/runs/qwen2.5-7b-health-medmcqa/lineage.csv \
  --only qwen2.5-7b-health-medmcqa-step50 \
  --sets mmlu_pro,medmcqa,medqa,pubmedqa,mmlu --formats exam,training
scripts/finetune/eval_jobs.sh status
scripts/finetune/eval_jobs.sh resubmit
```

**Publishing.** `publish_hf.py` puts the results and the models on the Hugging Face Hub, in
private repositories until they are made public there. Run it on a login node after `hf auth
login`, with the Python module loaded.
- `data` stages, as they are, `eval_package.py`'s two folders, the test bed's package and
  results, and the forgetting and confidence tables into one folder. Files are hard-linked, so
  staging costs no space or file quota. It takes the Iridis paths, which name the account,
  out of the JSON records. It also writes the dataset card: what each folder holds, the tables
  the viewer shows, the source datasets at their revisions with their licences, and CC BY 4.0
  for ours. The files give question ids, never question text. `--upload ORG/NAME` sends the
  staged folder.
- `models` makes one repository per finished run: every checkpoint on a branch named after its
  step, and the last on `main` too. The card gives the base model's licence, how to load each
  branch and the training settings. Qwen2.5-3B's and -72B's licences need their `LICENSE`
  file and "Built with Qwen", and Qwen2.5-3B's is for research only. Without `--upload` it
  prints the plan and the cards.

On 6 Dec 2026 staging the 1 Dec package and the test bed took 13 s and 0.1 GB: 3,468 files,
1.0 GB. The ten finished runs' checkpoints come to 222 GB, of which 4.2 GB are the 72B
adapters.

```bash
module load python/3.12.6
PYTHONPATH=src ~/venvs/ablation-venv/bin/python scripts/finetune/publish_hf.py data \
  --out /scratch/$USER/hf-data --models-org ORG \
  --folder finetune_evals=/scratch/$USER/evals/share/finetune_evals \
  --folder finetune_evals_results=/scratch/$USER/evals/share/finetune_evals_results \
  --folder ablation_testbed=/scratch/$USER/testbed/package \
  --folder ablation_testbed_results=/scratch/$USER/testbed/results \
  --extra forgetting=/scratch/$USER/forgetting/full \
  --extra confidence=/scratch/$USER/evals/confidence
PYTHONPATH=src ~/venvs/ablation-venv/bin/python scripts/finetune/publish_hf.py models \
  --runs /scratch/$USER/finetune/runs --org ORG --dataset ORG/NAME
```

## Checks

`tests/test_finetune.py` runs on a tiny random Qwen2 model and a character-level tokenizer:
- the training text format, and the clean-up of explanations;
- the copy check finds copies and ignores stock wording and stock option lists;
- only answer tokens are scored, and the loss equals the standard one;
- the learning-rate schedule, and that each example is used once per pass;
- micro-batches stay within the token budget;
- training lowers the loss and saves on schedule;
- a written checkpoint reloads with the trained weights, with tied and untied embeddings;
- splitting the layers across devices, with or without gradient checkpointing, leaves the
  loss and every gradient unchanged. This runs on the CPU, where both "devices" are the
  same, so the moves between real GPUs are first tested by the 7B timing run;
- LoRA trains only the adapters, with or without gradient checkpointing, and leaves every
  base weight unchanged;
- an adapter checkpoint names its base, its `model_id` changes with the base's commit, and
  it loads merged into the base with the trained model's outputs;
- a run stopped and resumed (killed after saving its state at a checkpoint, then out of time
  after one step) ends with the same losses and weights as an unbroken run, for full and
  LoRA training;
- `train.py` itself, run as 8 one-step jobs with `--resume`, writes the same `log.csv`,
  validation losses and checkpoint fingerprints as one job, refuses to restart a begun run
  without `--resume`, counts the time each job spent on its last state save, and leaves no
  saved state behind, not even a half-written one;
- two jobs killed in turn while swapping in a new state still leave the last complete one;
- a full run starts from the stored weights exactly, whether they are stored in bfloat16,
  float16 or float32.

The LoRA tests need the `finetune` dependency group (`uv sync --group finetune`): peft and
accelerate, and bitsandbytes on Linux. 4-bit loading needs a GPU, so it is first tested by the
QLoRA smoke run.

`tests/test_evaluation.py`, on the same tiny model:
- the question texts follow lm-eval's mmlu, medmcqa and medqa prompts;
- the training format tokenises exactly as the training text did;
- reusing the worked examples' computation gives the same logits as a full pass, including
  when a question shares all but its last token, or nothing, with the one before;
- each option's log-likelihood equals a separate pass, and the answer is the most likely
  option (per character in the training format);
- GSM8K answers are read after "####", else "The answer is", else the last number.

On Qwen2.5-0.5B (CPU, 48 examples, 6 steps) the scripts ran end to end:
- validation loss fell from 3.28 to 2.87;
- the two checkpoints chained correctly in `lineage.csv`;
- both reloaded and scored MMLU-Pro questions.

Rerunning with a different micro-batch size and the memory probe gave the same model fingerprints.
