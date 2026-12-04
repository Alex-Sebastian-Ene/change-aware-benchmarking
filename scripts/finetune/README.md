# Fine-tuning: checkpoints along a training run

Trains every weight of a base model on one subject's questions and answers, saving
checkpoints along the way. Each checkpoint is a separately tracked model whose parent is the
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

All configs are in `configs/finetune/`, and every base is pinned to the commit the leaderboard
evaluated.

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
  same, so the moves between real GPUs are first tested by the 7B timing run.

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
