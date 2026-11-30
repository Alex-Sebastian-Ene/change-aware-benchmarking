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

## Test bed for change detection

Damaged copies of Qwen2.5-1.5B (600) and Qwen2.5-7B (200), each answering every held-out
MMLU-Pro question (10,225) and every MMLU question (14,042), with each copy's true change. The
package leaves out every question that copies one of the 1,807 MMLU-Pro targeting questions:
210 of MMLU-Pro's (MMLU-Pro repeats some of its questions, 32 of these word for word) and 1,164
of MMLU's. It is
a test bed for checking whether a change detector (our IRT, MIRT and MBAT models) finds a
change, measures it, and stays quiet when there is none. The code is
`src/cabench/testbed.py`; the configs are `configs/ablation/testbed*.yaml`.

A **ladder** damages a base model one way at four nested doses (each stage keeps the stage
before's damage, like training checkpoints), so a detector can be asked about the change from
the base model and from the stage before. Kinds: random neurons, random heads, neurons
targeted at one MMLU-Pro subject (all layers, first half or second half), random neurons in
one third of the layers (bands), and seeded Gaussian noise on every attention and MLP weight
matrix. `testbed.yaml` lists the ladders and their doses.

**Recipes, not weights.** All 800 copies as weights would take 2.5 TB. A variant is its
recipe (kind, seed, target, layers, dose) and its id is a hash of the recipe and the base
model's commit. `testbed_score.py` loads a base model once per job, builds each stage inside
it (`Editor`), asks the questions (`BatchedScorer`) and restores the weights.
`testbed_weights.py` writes chosen variants out as models for the pinned harness, built the
same way (`tests/test_testbed.py` checks the written weights equal the scored ones). A
targeted variant also needs the ranking file its units were chosen from: the scoring job saves
each ladder's unit order (`_orders`), a resumed job stops if the order has changed, and
`testbed_weights.py --results` stops unless its order is the scored one.

**One folder, one run.** A variant's folder is named by its ladder and stage, which say nothing
of its doses. So a job that finds answers in a folder checks them first (`variant.json`: the
variant id, base commit, batching and `--limit`) and stops if they are another run's, as does
`testbed_truth.py`: score pilots and other configs into folders of their own.

**One way of asking.** bf16 rounding flips near-tied answers when the batch or the GPU type
changes, so every model of a base is asked in exactly the same batches (fixed by the
questions, the tokenizer and `--batch-size`, `--max-tokens` and `--max-cache-tokens`, which
`variant.json` records) on L4s only. `BatchedScorer` runs each group's shared worked
examples once per model and gives the same log-probabilities as asking one question at a
time (to 1e-4 in the tests).

**Doses** came from two pilots on 1,500 held-out MMLU-Pro questions
(`testbed_pilot.yaml`) and on all of them for targeting (`testbed_pilot_targeted.yaml`),
aiming at four stages from about -0.5 to -15 points.

**Targeting.** Attribution (`score_units.py`) does not pick neurons whose loss falls on one
subject, on the 1.5B over all held-out MMLU-Pro questions:
- attribution for the subject minus the mean over the others (`target_scores`, the earlier
  study's rule): health fell as much as the other subjects at every dose (0.02 to 0.2% of
  neurons, -0.7 to -7.5 points on health against -1.3 to -7.9 elsewhere). Its picks included
  neurons that matter for every subject: the first 50 from the 1.5B's second half held 11 of
  the 20 with the highest mean attribution, among them layer 27 neuron 3927, which alone costs
  about 4 points on every subject;
- attribution minus the largest over the other subjects, leaving out the top 0.1% by mean
  (`specific_scores`): health moved by less than 2 points up to 0.2%, while law neurons cost
  law 3 to 4 points and biology 10 to 15.
Attribution is a first-order estimate summed over the whole prompt, worked examples included,
and it misjudges what zeroing does. `score_activity.py` instead measures how strongly each
neuron writes on each subject's own question tokens (`neuron_activity`), and
`testbed_pilot_activity.yaml` tries ranking by it (`activity_scores`): activity on the subject
minus the mean (`activity`) or the largest (`activity-margin`) over the others.

**MMLU and efficbench.** Our MMLU prompts and scoring reproduce the Open LLM Leaderboard's,
where efficbench's MMLU answers come from: KnutJaegersberg/Qwen-1_8B-Llamafied, scored by the
test bed's scorer in float16 (`configs/ablation/efficbench_check.yaml`), picked the
leaderboard's option on 99.66% of 13,988 questions, and all 48 differences were near-ties.
But efficbench numbers questions in the leaderboard's order, not cais/mmlu's, so its
`abstract_algebra_0` is not our `abstract_algebra/0`: `efficbench_map.py` joins the two by
question text, and the package ships the table (`mmlu_efficbench_items.csv`). That model's
`merges.txt` is cut off at 1 MiB; the check loads a copy without the cut line, as the
tokenizer of the time read it.

### Running it

All from `~/gdp/ablation` on Iridis. The run's jobs table (`run.tsv`) is kept apart from the
evaluations' and the pilots' (`jobs.tsv`):

```bash
export TABLE=/scratch/$USER/testbed/run.tsv STEP=testbed_score CPUS=1
R=/scratch/$USER/testbed/results
# 1. Check the plan and the batches (no model is loaded; tokenizing takes a few minutes).
python scripts/ablation/testbed_score.py --config configs/ablation/testbed.yaml \
  --base qwen2.5-1.5b --out $R --dry-run
# 2. Submit: one line per job, sized by the config's `jobs` section (--kinds for some kinds).
python scripts/ablation/testbed_jobs.py --config configs/ablation/testbed.yaml --out $R |
  while IFS=$'\t' read -r name time mem account partitions args; do
    MEM=$mem ACCOUNT=$account PARTITIONS=$partitions \
      scripts/finetune/eval_jobs.sh submit "$name" "$time" $args
  done
# 3. Resubmit pre-empted jobs (they carry on from the last finished set). Look at a job that
#    failed or ran out of memory before resubmitting it: it would fail again. A job given a
#    ladder name the config no longer has stops (FAILED), rather than score nothing.
scripts/finetune/eval_jobs.sh resubmit
# 4. The package: true changes, answer matrices, the efficbench map and a README (CPU; for
#    all 802 models it took 5 minutes and about 4 GiB, so it can run on the login node; two
#    builds under different PYTHONHASHSEEDs gave identical files on 1 Dec 2026).
python scripts/ablation/testbed_truth.py --config configs/ablation/testbed.yaml \
  --results $R --out /scratch/$USER/testbed/package \
  --mmlu-map /scratch/$USER/testbed/mmlu_efficbench_items.csv
# 5. 40 of the 1.5B variants as models, for the pinned harness (CPU, amd_student): two
#    whole ladders of each kind. 9 minutes, 10.0 GiB peak. Rerun, it writes nothing again but
#    lists any written variant lineage.csv lacks (move lineage.csv aside to rebuild it).
sbatch -p amd_student -A student -c 1 --mem=13G --time=00:30:00 \
  scripts/slurm/ablation.sbatch testbed_weights --config configs/ablation/testbed.yaml \
  --base qwen2.5-1.5b --results $R --out /scratch/$USER/testbed/weights \
  --ladders <10 ladder names>
```

The 40 written on 30 Nov 2026 (116 GB, `weights/lineage.csv`) are the ladders random_neuron
s100 and s101, random_head s200 and s201, band_neuron early-s300 and late-s300, noise s400 and
s401, and targeted_neuron health and law (activity-margin). `lineage.csv` lists them as
`submit_evals.sh` and `evaluate.py --lineage` read lineage tables (variant, model_repo
`testbed/<variant>`, model_id, path first).

(Run the Python lines with the venv and environment that `ablation.sbatch` sets up.)

The full run (30 Nov 15:50 to 1 Dec 10:35, 2026) was 45 jobs on the 7 L4s one user can hold at
once (`l4` 2, `scavenger_l4` 3, `ecsstudents_l4` 2): 114.6 GPU-hours, 118.7 with the attempts
that ran out of memory or were pre-empted. With 1 CPU, a 1.5B variant took 170 s on MMLU-Pro
and 139 s on MMLU, a 7B variant 627 s and 515 s (means over all 601 and 201 models), plus 44 s
to build a 7B noise stage. Peak memory was 4.2 GiB for the 1.5B (4.4 targeted; 4.8 with a noise
ladder, which keeps a copy of every weight it perturbs) and 5.4 GiB for the 7B (5.9 targeted,
15.2 with a noise ladder). A job lets go of one ladder's saved weights before the next ladder
saves its own (`Editor.close`); before that fix a 7B job with two noise ladders held both
copies at once and ran out of memory at 19G (30 Nov 2026). The GPUs were 97% busy on average
(90-98% per job, from the jobs' nvidia-smi logs).
A resubmitted job queues behind every older one, whatever their `nice` (job age outweighs
it), so the three 7B noise jobs resubmitted after that fix were moved to `ecsstudents_l4`,
whose two L4s would otherwise have sat idle: `scontrol update JobId=<id>
Account=ecsstudents Partition=ecsstudents_l4 QOS=ecsstudents` (without the QOS the job waits
forever as `InvalidQOS`).

**Result** (tables in the package README): the four stages run from a near-null to plain
damage on both bases. At stage 1 about half the variants' MMLU-Pro changes are not
significant (medians -0.1 to -0.9 points by kind); at stage 3, 198 of 200 are; stage 4 ranges
from -4.7 (targeted) to -32.6 points (7B early band). Targeted ladders hit their own subject
harder than the others' mean in 13 of 14 subjects in the 1.5B (`activity-margin`; chemistry
is the exception, and `activity` misses 5) and in all 14 in the 7B, by a median 12 points at
stage 4. In 19 of 200 ladders a stage scores higher on MMLU-Pro than the stage before (by up
to 1.2 points; 8 on MMLU, up to 2.6), so stages are ranked by their true change. These figures
come from the package of 1 Dec 2026, which leaves out the 210 MMLU-Pro copies of targeting
questions; with them, `activity` missed 3 and 18 ladders rose.
The scorer copies only the options' log-probabilities to the CPU. Copying each batch's whole
vocabulary grows memory by about 5 GiB over MMLU.
