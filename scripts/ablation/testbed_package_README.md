# Ablation test bed for change detection

Damaged copies ("variants") of two base models, Qwen2.5-1.5B and Qwen2.5-7B, each scored on
every held-out MMLU-Pro and MMLU question, with each variant's true change. It is for
checking whether a change detector, such as our IRT and MIRT models, finds a change when
there is one, measures its size, and stays quiet when there isn't one.

The variants come in **ladders**. A ladder damages its base model one way at four increasing
doses. Each stage keeps the previous stage's damage and adds more, like the checkpoints of a
training run. So a detector can be asked two things: how far a stage is from the base model,
and how far it is from the stage before.

<!-- contents -->

## Kinds of damage

| Kind | What a stage does | Dose |
|---|---|---|
| `random_neuron` | zeroes MLP neurons drawn in a random order (one order per seed) | share of all neurons |
| `random_head` | zeroes attention heads drawn in a random order | share of all heads |
| `targeted_neuron` | zeroes the MLP neurons that write most on one MMLU-Pro subject's questions compared with the other subjects (`select`: `activity-margin` against the most active other subject, `activity` against their mean), from all layers or the first half only (`layers`) | share of all neurons |
| `band_neuron` | zeroes random neurons from the early, middle or late third of the layers only | share of all neurons |
| `noise` | adds Gaussian noise along one seeded direction to every attention and MLP weight matrix, scaled to each matrix's standard deviation | that scale |

Random and noise damage spreads over every subject. Targeted damage falls mostly on its
subject: a test for detectors that measure change per subject (MIRT). Bands vary where in
the network the damage is.

<!-- changes -->

## Files

- `variants.csv`: one row per model, with the base models as stage 0. Columns: `variant_id`
  (a hash of the recipe and the base model's commit; a base model's is its name), `name`,
  `base`, `ladder`, `stage`, `parent_id` (the stage before; empty at stage 1, whose parent is
  the base model), the recipe (`kind`, `unit`, `seed`, `target`, `layers`, `select`, `dose`),
  `n_units` zeroed (empty for noise), and the accuracy on each set. It joins the answer
  matrices by `name`.
- `truth.csv`: the true change of each variant, per set (`mmlu_pro`, `mmlu`), against its base
  model and against its parent (`against` = `base` or `parent`; for stage 1 the parent is the
  base model), on the whole set (`level` = `set`) and on each subject (`level` = `subject`).
  Columns: `n` questions, `base_accuracy` (of the reference model), `accuracy`, `change`
  (accuracy difference as a fraction) with a paired 95% interval `low`-`high`,
  `base_only_right` and `model_only_right` (questions only one of the two got right),
  `answers_changed` (share of questions whose chosen option differs), McNemar's exact `p`,
  and the Benjamini-Hochberg `q` over one comparison's subjects.
- `responses_mmlu_pro.npz`, `responses_mmlu.npz`: the answer matrices, models by questions:
  `correct` (1 if right) and `pred` (index of the chosen option), both int8, with `models`
  (names as in `variants.csv`) and `questions` (question ids). This is what an IRT model reads.
- `excluded.csv`: questions left out of every model's answers, and why.
- `mmlu_efficbench_items.csv`: each MMLU `question_id` here (`subject/k`, cais/mmlu's order)
  with efficbench's `item_idx` and `item_id`. **efficbench numbers questions in the Open LLM
  Leaderboard's order, not cais/mmlu's**: its `abstract_algebra_0` is not our
  `abstract_algebra/0`. Reorder our answers with this table before using item parameters fitted
  on efficbench's matrix. It joins the two by question text; 54 questions whose text and
  options appear twice in a subject are paired in order (`duplicate_text`).
- `ablation_testbed_results/`, shipped separately (`ablation_testbed_results.zip`; unzip it
  next to this folder): what this package was built from. Per model, its answers with every
  option's log-probability (`<name>/mmlu_pro.parquet` and `<name>/mmlu.parquet`: question_id,
  answer, pred, correct, ll) and its scoring record (`<name>/variant.json`); per zeroing
  ladder, its unit order (`_orders/<ladder>.npy`: stage k zeroes the first `n_units` of it).
  These answers cover every question scored, including the ones this package leaves out:
  drop the questions in `excluded.csv` before using them with this package.

## Using it

1. Fit or calibrate the detector without these variants (for example on other models' answers).
2. For each variant, give the detector its answers (or the subset an adaptive test would ask),
   with its base model's or its parent's answers, and record its estimate of the change and
   whether it calls the change real.
3. Compare with `truth.csv`. A true change with `q` < 0.05 should be found; a stage whose
   true change is near zero and not significant is a check on false alarms. Ladders give
   sequences: a detector should rank a ladder's stages by their true changes, which do not
   always fall stage by stage (see the counts under the tables above).

## What the true change is, and what to watch for

- **True change is measured, not assumed.** It is the change in accuracy on the whole set,
  on exactly the questions each model answered. A dose says how much was damaged, not how
  much the answers changed: two ladders of one kind at one dose can differ.
- **Answers change before accuracy does.** A stage whose accuracy hardly moves still changes
  many answers (`answers_changed`): at stage 1 a median of 18% of the 1.5B's MMLU-Pro answers
  and 10% of the 7B's (10% and 5% on MMLU). Some move from one wrong option to another; the
  rest flip between right and wrong both ways (4 to 7% of questions), which mostly cancels out
  in accuracy. A detector that reads response patterns will see change there that accuracy
  barely shows; `base_only_right` and `model_only_right` count the flips.
- **Rounding noise.** The models run in bfloat16. Asking the same model the same question in
  a different batch, or on another type of GPU, can flip an answer whose options were nearly
  tied (3 to 11% of answers in small models, with no change in accuracy). Every model of a
  base was asked in exactly the same batches on the same type of GPU (NVIDIA L4), so the
  differences between them come from their weights only. Rescoring a model elsewhere will
  not reproduce its answers exactly.
- **Held-out questions.** The targeted neurons were chosen on 1,807 MMLU-Pro questions (15%
  of each subject). They are left out here, and so is every other MMLU-Pro or MMLU question
  that copies one of them (most of its wording, or its stem and options): MMLU-Pro repeats
  some of its own questions, and MMLU shares many with it. `excluded.csv` lists them all,
  with why.
- **Neurons that matter everywhere.** A few neurons matter for every subject; in the 1.5B the
  top one (layer 27, neuron 3927) alone costs about 4 points on every subject. Targeted
  ladders rank neurons by how much more they write on their own subject than on the others,
  which puts such neurons low, and leave out the 0.1% that write most overall. Random and
  band ladders may draw them, and a ladder that does shows a step at that stage: the 7B's
  `random_neuron` s106 loses 4.5 points on MMLU-Pro at stage 1, on every subject, where its
  kind's median is -0.3, and the 1.5B's s107 and s133 lose 5 to 7 points at stage 2 (median
  -1.2 on MMLU-Pro, -1.7 on MMLU). That is real damage, measured like any other.
- **Floors.** MMLU-Pro has ten options (chance is 10%) and MMLU four (25%). The largest doses
  bring some models close to chance: the 7B's early-band ladders end at 25-26% on MMLU.
- **Same scoring as efficbench's MMLU data.** The prompts and scoring here follow lm-eval's
  MMLU (five worked examples, the letter with the highest log-probability). Scored this way,
  KnutJaegersberg/Qwen-1_8B-Llamafied picked the same option as on the Open LLM Leaderboard,
  where efficbench's answers come from, on 99.66% of 13,988 questions matched by text; all 48
  differences were near-ties (top two options within 0.05 nats).
