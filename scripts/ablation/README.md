# Ablation: forgetting by zeroing heads and neurons

Makes copies of a base model with some attention heads or MLP neurons zeroed, then
evaluates each copy on MMLU-Pro with the pinned harness. Zeroing a unit is a weight edit
(its columns of `o_proj` or `down_proj`), so every copy saves and loads like any model.
The code is in `src/cabench/ablation.py` (weights, doses, variants) and
`src/cabench/ablation_scoring.py` (prompts, unit scores, accuracy under ablation).

Two kinds of selection:
- **random**: a random draw of units per seed, a control for general damage;
- **targeted**: units ranked by how much one subject's answers depend on them (attribution
  on the targeting questions, contrasted with the other subjects), for forgetting aimed at
  that subject.

Doses are fractions of all heads or all neurons and are nested: a larger dose removes
everything a smaller one does.

Fine-tuning runs, which add gains and real training checkpoints, are in `scripts/finetune/`.

## Targeting questions

`configs/ablation/mmlu_pro_targeting.csv` holds 1,807 MMLU-Pro test questions, 15% of each
subject chosen at random (`make_targeting_set.py`, seed 0). Scoring and the pilot use only
these. **Leave them out of every analysis of change** (match `question_id` to the items
table's `source_index`); picking units with the questions that measure the change would
overstate the forgetting.

## Where each step runs

| Step | Script | Where | Starting request |
|---|---|---|---|
| Download model and data | `fetch.py` | login node, in the container | none |
| Score units | `score_units.py` | L4: `-p ecsstudents_l4 -A ecsstudents --gres=gpu:1` | from the smoke run |
| Dose pilot | `pilot.py` | L4, as above | from the smoke run |
| Write variants | `make_variants.py` | CPU: `-p amd_student -A student` | `-c 1`, from a one-variant run |
| Evaluate | Joe's `eval.sbatch` via `submit_evals.sh` | A100: `-p a100 -A ecsstudents` | from a timed run |

Evaluations stay on the A100s: the pinned MMLU-Pro config fixes `batch_size: 32` as part of
its `config_id`, which may not fit an L4's 24 GB, and a different batch size would be a new
config whose answers don't pool with the public ones.

**Ask for what the job uses.** Every request below is a starting point for a short smoke
run. After each run, read the job's `run.json` (`peak_rss_gib`, seconds per question, peak
GPU memory), `seff <jobid>` and `/scratch/$USER/ablation_logs/gpu-<jobid>.csv` (GPU use every
30 s), then size the next job: time about 1.3 x the measured run time, memory about 1.3 x
`peak_rss_gib`. Don't size memory from Slurm's MaxRSS: it samples every 30 s and missed a
spike that killed a 1 GB job. `scripts/ablation/watch_jobs.sh JOBIDS` waits until jobs fail
or finish (or 15 minutes pass) and prints their state, progress and GPU use.

Measured on 25 Nov 2026 with 1 CPU: scoring and pilots on the L4s over the 1,807 targeting
questions, variants on `amd_student`:

| Step | Model | Run time | Peak memory | GPU memory | Request |
|---|---|---|---|---|---|
| `score_units` | 0.5B | 4 min | 1.9 GiB | 3.8 GB | `--mem=2500M --time=00:06:00` |
| `score_units` | 1.5B | 9.5 min | 3.0 GiB | 8.9 GB | `--mem=4G --time=00:13:00` |
| `pilot`, 15 passes | 0.5B | 12.5 min | 2.0 GiB | under 4 GB | `--mem=2500M --time=00:17:00` |
| `pilot`, 14 passes | 1.5B | 31 min | 4.0 GiB | about 9 GB | `--mem=5G --time=00:40:00` |
| `make_variants`, 12 variants | 1.5B | 3.3 min (16 s each) | 3.8 GiB | none | `--mem=5G --time=00:07:00` |

`seff` reported 6.79 MB for a one-variant run whose real peak was 3.94 GiB: the job ended
before Slurm's first sample.

## One-time setup on Iridis

1. The pinned container and its Python packages, as in Part 1 of `docs/eval-pipeline.md`
   on `feature/own-runs`: `vllm_sandbox/` and `ctr-venv/` in `/scratch/$USER`, and the
   `ctr` shell function from 1.1.
2. Two checkouts: this branch at `~/gdp/ablation`, and the evaluation pipeline with
   local-checkpoint support at `~/gdp/change-aware-benchmarking`.
3. Log folders, which Slurm won't create:

   ```bash
   mkdir -p /scratch/$USER/ablation_logs /scratch/$USER/eval_logs
   ```

4. Download each base model and MMLU-Pro at their pinned revisions (compute nodes are
   offline):

   ```bash
   cd ~/gdp/ablation
   ctr env HF_HOME=/scratch/$USER/hf_cache PYTHONPATH=src /scratch/$USER/ctr-venv/bin/python \
     scripts/ablation/fetch.py --config configs/ablation/qwen2.5-0.5b-pilot.yaml
   ```

   Repeat with `configs/ablation/qwen2.5-1.5b.yaml`.

**Without the container** (scoring, pilot and variants only; evaluations always need it): a
venv from the `python/3.12.6` module with the same versions as `uv.lock`.
- Put it in home, not scratch. Scratch allows 614,400 files per user (`myquota`), and torch
  alone is over 20,000 small files.
- The module sets `PYTHONPATH` to its own packages, which overrides the venv's, so unset it
  first.

```bash
module load python/3.12.6 && unset PYTHONPATH
python3 -m venv ~/venvs/ablation-venv
~/venvs/ablation-venv/bin/python -m pip install --no-cache-dir \
  torch==2.14.1 transformers==5.20.1 safetensors==0.8.0 datasets==5.1.0 pyarrow==26.0.0 \
  pandas==3.0.6 numpy==2.5.3 pyyaml==6.0.3 huggingface-hub==2.2.0
cd ~/gdp/ablation
PYTHONPATH=src HF_HOME=/scratch/$USER/hf_cache ~/venvs/ablation-venv/bin/python \
  scripts/ablation/fetch.py --config configs/ablation/qwen2.5-0.5b-pilot.yaml
```

Then add `--export=ALL,ABL_PYTHON=$HOME/venvs/ablation-venv/bin/python` to each
`sbatch` line below.

## Steps

All `sbatch` lines run from `~/gdp/ablation`. `S=/scratch/$USER/ablation`.

**1. L4 smoke (0.5B, 20 questions).** Checks the container runs on an L4 (Joe has only
checked the A100s) and measures speed and memory:

```bash
sbatch -p ecsstudents_l4 -A ecsstudents --gres=gpu:1 -c 2 --mem=6G --time=00:15:00 \
  scripts/slurm/ablation.sbatch score_units \
  --config configs/ablation/qwen2.5-0.5b-pilot.yaml --out $S/scores/smoke-0.5b --limit 20
```

**2. Score and pilot 0.5B.** Score all 1,807 targeting questions, then run the wide dose
curve in `qwen2.5-0.5b-pilot.yaml` (one pass over the questions per variant, plus the base):

```bash
sbatch -p ecsstudents_l4 -A ecsstudents --gres=gpu:1 -c 2 --mem=<from 1> --time=<from 1> \
  scripts/slurm/ablation.sbatch score_units \
  --config configs/ablation/qwen2.5-0.5b-pilot.yaml --out $S/scores/qwen2.5-0.5b
sbatch -p ecsstudents_l4 -A ecsstudents --gres=gpu:1 -c 2 --mem=<...> --time=<...> \
  --dependency=afterok:<score job> scripts/slurm/ablation.sbatch pilot \
  --config configs/ablation/qwen2.5-0.5b-pilot.yaml \
  --scores $S/scores/qwen2.5-0.5b/scores.parquet --out $S/pilot/qwen2.5-0.5b
```

`dose_curve.csv` has accuracy per variant, dose and subject. Pick doses that give a
spread of damage, from barely measurable to large but above chance (10%).

**3. Score and pilot 1.5B** the same way with `configs/ablation/qwen2.5-1.5b.yaml` (time the
smoke first: a 1.5B model is slower). Then set the final doses in that file.

**4. Write the variants (CPU).** Dry run first. It only lists each variant and its unit
count, and is light enough for the login node (7 s for 1.5B):

```bash
ctr env HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=src \
  /scratch/$USER/ctr-venv/bin/python scripts/ablation/make_variants.py \
  --config configs/ablation/qwen2.5-1.5b.yaml \
  --scores $S/scores/qwen2.5-1.5b/scores.parquet --out $S/variants --dry-run
```

Then write one variant (`--only <name>`) to time it, and the rest with a request sized from
its last line, which gives the time per variant and the peak memory:

```bash
sbatch -p amd_student -A student -c 1 --mem=<...> --time=<...> \
  scripts/slurm/ablation.sbatch make_variants --config configs/ablation/qwen2.5-1.5b.yaml \
  --scores $S/scores/qwen2.5-1.5b/scores.parquet --out $S/variants
```

Each variant is `$S/variants/<variant>/model/` plus `ablation.json`, and a row in
`$S/variants/lineage.csv` with the parent model, recipe and `model_id` (a hash of the model
folder that the harness checks before evaluating). The 13 1.5B variants take 38 GB and 144
files of scratch. Before finishing a variant, `make_variants` reads its
saved weights back and stops unless exactly the chosen units are zero (plus any already
zero in the base). A bad write stays a `.partial` folder and is redone on the next run,
and reruns skip variants already written.

**5. Evaluate.** First the base model through the normal pipeline (Hub repo and commit), with
`LIMIT=200` to time it, then in full. Joe's `eval.sbatch` asks for 8 CPUs, 32 GB and
2 hours, so override them from the timed run:

```bash
cd ~/gdp/change-aware-benchmarking
sbatch -c 4 --mem=16G --time=00:20:00 \
  --export=ALL,MODEL_REPO=Qwen/Qwen2.5-1.5B,MODEL_SHA=e5dfabbcffd9b0c7b31d89b82c5a6b72e663f32c,CONFIG=configs/harness/mmlu_pro_hf-1dbe94b6372c.yaml,LIMIT=200,OUT=/scratch/$USER/eval_smoke \
  scripts/slurm/eval.sbatch
```

Check the prompts against that run before trusting the scores:

```bash
cd ~/gdp/ablation
ctr env PYTHONPATH=src HF_HOME=/scratch/$USER/hf_cache HF_DATASETS_OFFLINE=1 \
  /scratch/$USER/ctr-venv/bin/python scripts/ablation/check_prompts.py \
  <RUN_DIR>/leaderboard_mmlu_pro_pinned/samples.jsonl
```

Then the variants, one A100 job each. It prints the `sbatch` lines; add `SUBMIT=1` to submit:

```bash
scripts/ablation/submit_evals.sh $S/variants/lineage.csv \
  configs/harness/mmlu_pro_hf-1dbe94b6372c.yaml <time> <mem> 4
```

**6. Ingest** each run with Joe's `scripts/matrix/ingest_own.py`. The matrix stores
`ablation/<variant>` as the model and `model_id` as its revision; `lineage.csv` links each
one to its parent.

## Checks

`tests/test_ablation.py` runs on a tiny random Qwen2 model:
- zeroing a unit's weights equals removing its output at run time;
- attributions equal the exact slope of the loss;
- a written variant matches zeroing the same units in memory;
- a write that leaves the wrong units zero is rejected and never looks finished;
- doses are nested and seeded;
- `model_id` is stable.

On Qwen2.5-0.5B (CPU, 3 questions) the scripts ran end to end, and a written variant gave
bit-identical answers to the same ablation in memory.
