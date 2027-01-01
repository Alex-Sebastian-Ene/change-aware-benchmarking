# IRT baseline on MMLU (efficbench)

How well can a model's full MMLU score be estimated from k of its answers?
A from-scratch, tinyBenchmarks-style baseline: fit multidimensional IRT on known models,
pick k anchor items, and estimate unseen models' scores.

## Data
`Y`: 428 models x 14,042 MMLU items (5-shot, Open LLM Leaderboard), `Y[m, i] = 1` if correct.
Source: `mmlu_fields.pickle` from [efficbench](https://github.com/felipemaiapolo/efficbench/tree/master/data).
This is a stand-in until the MMLU-Pro matrix from `scripts/matrix/` is ready.

## Method
- **Split** models 70/15/15 by behavioural family, so no held-out model has a near-duplicate in train
  (`cabench.splits`).
- **MIRT** on train models: P(correct) = sigmoid(theta_m * alpha_i - beta_i), L2-regularised maximum likelihood (`cabench.irt`).
- **Selection**: random, subject-stratified (`cabench.baselines`), or IRT anchors (K-means on
  standardised [alpha, beta], one item per cluster, weighted by cluster size).
- **Estimators**: anchor-weighted accuracy; p-IRT (infer theta from the k answers, predict the rest);
  gp-IRT (blend of the two, weight fitted on validation).
- **Protocol**: D in {1, 2, 3, 5} and gp-IRT weights chosen on validation; test evaluated once.
  5 splits x 20 seeds x k in {10, 20, 50, 100, 200, 500}.

## Run
From the repository root:

```bash
uv sync --group irt
# put mmlu_fields.pickle in data/raw/
uv run python scripts/irt/efficbench.py                  # -> data/processed/efficbench_mmlu/
uv run --group irt python scripts/irt/run_experiment.py  # -> results/irt/  (~30-60 min on a laptop CPU)
uv run --group irt pytest
```

Notebooks `notebooks/irt_01_inspect_data`, `irt_02_fit_mirt` and `irt_03_results` look at the
matrix, a single MIRT fit, and the experiment results.

## Minimal IRT baseline
`notebooks/irt_04_baseline` is the reference point for later IRT changes. It uses a 1-D 2PL model.
It checks that the fit is sound (convergence, parameter sanity, held-out answer prediction,
calibration), then evaluates score estimation on test and saves `results/irt/baseline.csv`.

The protocol lives in `protocol.py`:
- **Methods** are (selector, estimator) pairs registered in `SELECTORS` / `ESTIMATORS`.
- **`evaluate`** runs any list of methods on the same splits, k values and seeds as the baseline.

A new method (for example information- or cost-aware selection) is one new function plus one
dictionary entry.

## Progression through V-optimality

The next three notebooks separate estimator, selector and model changes:

| Notebook | Question | Selectors | Dimensions |
|---|---|---|---|
| `irt_05_information_selection` | Does information beat representativeness? | random, anchors, static/adaptive Fisher | 1 |
| `irt_06_mirt` | Does multidimensional structure reduce error? | random only | 1, 2, 3, 5, 8 |
| `irt_07_voptimal` | Does matrix-aware selection help MIRT? | random, anchors, static/adaptive V-optimal | validation choice from 06 |

Each supports accuracy, p-IRT and the existing gp-IRT blend. Fit the item model on training
models and the gp-IRT weight separately for each split, selector and k on validation. In 06,
choose D using random + gp-IRT mean log validation MAE across budgets, then freeze it before
the test dimensionality sweep. Training-only PCA / Bernoulli parallel analysis and hidden-answer
validation log loss, Brier score and calibration ECE provide separate model diagnostics.

Run the notebooks in order, or run the same experiments from the repository root:

```bash
uv run --group irt python scripts/irt/run_progression.py
# Individual stages (run mirt before voptimal):
uv run --group irt python scripts/irt/run_progression.py --stage fisher
uv run --group irt python scripts/irt/run_progression.py --stage mirt
uv run --group irt python scripts/irt/run_progression.py --stage voptimal
# Reduced real-data integration check, NOT research results:
uv run --group irt python scripts/irt/run_progression.py --smoke
```

Full defaults remain five family splits, 20 seeds and k = 10, 20, 50, 100, 200, 500.
Outputs go to `results/irt/progression/{information,mirt,voptimal}/`; `--smoke` uses a separate
`results/irt/progression/smoke/` tree (one split, two seeds, k=10/20, 100 training epochs).
The original `baseline.csv` and legacy experiment are untouched.

Each stage saves `test.csv` (the existing metrics plus `n_dims`), `predictions.csv` (one row per
split/seed/k/selector/estimator/dimension/model), `validation_predictions.csv`, `gp_weights.csv`
and `paired.csv`. Per-model rows retain `model_id`, `true_score`, `pred_score`, `abs_error` and
`signed_error`. Scores are fractions; multiply errors and confidence limits by 100 for pp.
06 also saves `dimensionality.csv`, `response_validation.csv` and `chosen_dimension.csv`.

Implementation details that matter when interpreting results:

- The parameterisation is `sigmoid(theta @ alpha.T - beta)`: beta is an intercept. In 1D,
  Fisher information is `alpha**2 * p * (1-p)`. Static Fisher averages over training abilities.
- Adaptive methods start at the training mean, choose one item, reveal only that answer,
  and refit ability with item parameters frozen. One trajectory yields every k checkpoint.
  These selectors and static information designs are deterministic; rows repeated over seeds
  enable paired comparisons but are not independent samples.
- New experiments use a float64 Newton MAP solver on selected answers, with a small training
  covariance ridge. The baseline still defaults to its original Adam solver. Tests check
  solver agreement. p-IRT retains the baseline definition: actual seen answers, IRT predictions
  elsewhere, averaged across the full benchmark.
- Accuracy on intentionally informative subsets is usually biased. Keep it as an ablation;
  the validation-fitted blend can put zero weight on it. gp-IRT does not guarantee improvement.
- V-optimality uses `M = alpha.T @ alpha / Q`, targeting mean **logit prediction variance**
  over all MMLU items, following [Krumdick et al., Eq. 6](https://arxiv.org/html/2604.01418v1#S3.SS2).
  It is a local covariance approximation with fixed item parameters, not a calibrated score
  interval. Static designs accumulate expected training information; adaptive designs
  recompute accumulated information at the updated ability. The Fisher adaptation follows
  [Fluid Language Model Benchmarking](https://arxiv.org/abs/2509.11106).
- Paired comparisons match model-level errors, average seeds within models and models within
  splits, then bootstrap paired split means. Negative delta MAE means improvement. Five
  overlapping family splits provide limited evidence; these CIs describe split variability.

This progression stops at V-optimal MIRT. It adds no token-cost selection, cross-benchmark
pool or task-holdout prediction. Its loaders still expect the complete efficbench matrix.

## Parent and fine-tuned child pairs

`run_pairs.py` asks whether IRT measures the score change between a model and its parent. It
reads the store from `scripts/matrix/build_tables.py` (the matrix, `items.parquet`,
`models.parquet`) and the leaderboard's `contents.parquet`, which labels fine-tuned models.

```bash
uv run --group irt --group matrix python scripts/irt/run_pairs.py --data DATA
# Quick integration check, not results:
uv run --group irt --group matrix python scripts/irt/run_pairs.py --data DATA --smoke
```

- **Pairs** come from `parent_model`. Siblings agreeing on 99% or more of items count once.
- **Folds** hold out whole lineages: item parameters never see a tested model's family.
- **Truth** is the child's full-benchmark score minus the parent's, on items both answered.

| Method | How the change is estimated from k child answers |
|---|---|
| `random + paired` | mean answer difference on random items (the baseline to beat) |
| `random + IRT score gap` | child p-IRT score minus the parent's full score |
| `V-optimal + IRT score gap` | the same, with adaptive V-optimal items; conformal intervals from other folds' pairs |
| `random + parent model` | child modelled from the parent (`cabench.pairs`) |
| `random + corrected parent model` | the same, with a cross-fitted bias correction and intervals |

Outputs go to `results/irt/pairs/<benchmark>/`: `summary.csv`, `paired.csv` (against the paired
baseline), `heldout_losses.csv` (does the frozen item model need extra terms?), `checks.csv`
(the pass criteria at the top of `run_pairs.py`), `predictions.csv`, `pairs.csv` and
`protocol.csv`. Own fine-tuned runs need `parent_model` filled in by `build_tables.py` first.

`efficbench_pairs.py` runs the same protocol on real pairs already in the efficbench MMLU matrix,
using the links and evidence in `efficbench_lineage.csv`. `efficbench_parents.py` first adds
parents missing from that matrix, about 740 MB of public leaderboard details, and checks them
against models already in it. Results go to `results/irt/pairs/efficbench_mmlu_extended/`, or
`efficbench_mmlu/` without the added parents.

```bash
uv run --group matrix python -I scripts/irt/efficbench_parents.py
uv run --group irt python scripts/irt/efficbench_pairs.py
```

`fit_speed.py` times gradient-descent and Bayesian IRT fits and scores them on held-out answers
(`results/irt/bayesian/fit_speed.csv`). `plot_pairs.py` draws presentation figures for the pair
results and that timing into `results/figures/`, following `design.md`.

### Pair-study scripts (`scripts/irt/pairs/`)

The scripts behind the pair studies of 1-4 Dec 2026: our own fine-tunes and the ablation test
bed as pairs, interval methods, flip strata, sequential stopping, the Liu allocation and the
Zhang baselines. They find the repository root from their own place, so they run from any
folder. Drivers (`run_*`) fit and write a results folder. Read-outs (`readout_*`, `power_*`)
only read and print tables; the judging rules they share are in `judging.py`. Each script's
docstring names its inputs, its folder and its command.

`locations.py` reads the two packages that are not part of efficbench from one place each. A
script that needs a missing package stops and names the variable.

| Variable | Package | Default |
|---|---|---|
| `CABENCH_FINETUNE` | our fine-tune evaluations (`models.csv`, `report/`, `responses_*.npz`) | `data/raw/finetune_evals/finetune_evals` |
| `CABENCH_TESTBED` | the ablation test bed (`variants.csv`, `truth.csv`, `responses_*.npz`) | `data/raw/testbed/package` |

The drivers reuse `run_pairs.run_folds`. Those that add methods replace `run_pairs` functions
when imported, rather than change `run_pairs.py`, so the five existing methods stay as they
are. Each docstring names what it replaces. `<mode>` is `extended` (efficbench pairs),
`ownruns` (our fine-tunes) or `testbed`. Drivers take `--smoke` for a quick check that writes
a `_smoke` folder. The IRT fit depends slightly on the BLAS thread count, so a rerun of
`random + corrected parent model` agrees to about 1e-3, not bit for bit.

Prefix each command with `uv run --group irt python scripts/irt/pairs/`:

| Results folder in `results/irt/pairs/` | Driver | Read-outs |
|---|---|---|
| `efficbench_mmlu_extended/` | `../efficbench_pairs.py` | `readout_extended.py flips`, `readout_extended.py read 0.01` |
| `efficbench_mmlu_<mode>/` (ownruns, testbed) | `run_own_pairs.py <mode>` | `readout_own_pairs.py <mode> 0.01` |
| `efficbench_mmlu_<mode>_intervals/` | `run_intervals.py <mode>` | `readout_intervals.py <mode>`; `readout_intervals_testbed.py` (test bed, per base) |
| `efficbench_mmlu_<mode>_intervals2/` | `run_intervals_round2.py <mode>` | `readout_intervals_round2.py <mode>` |
| `efficbench_mmlu_<mode>_flips/` | `run_flip_strata.py <mode>` (maps from `flip_maps.py`) | `readout_flip_strata.py <mode>` |
| `efficbench_mmlu_<mode>_stopping2/` | `run_stopping_wor.py <mode>` | `readout_stopping_wor.py <mode>` |
| `efficbench_mmlu_<mode>_flips2/` and `_zhang_v3/` | `run_liu_zhang.py <mode>` | `readout_liu_zhang.py <mode> liu\|zhang\|mdad` |

Earlier runs whose code is no longer here (decision log, 5 Dec): `_stopping/` (with-replacement
draws; read by `readout_stopping.py <mode>`), `_zhang/` and `_zhang_v2/` (the ridge calibrated on
one mean per model and on every row; `_zhang/` is read by `readout_conformal_recheck.py <mode>`)
and `_intervals2_saved/`.

`readout_conformal_recheck.py <mode> [population]` reads `_intervals2/` and `_zhang/` and
recomputes every conformal interval of the pair runs: V-optimal, scaled conformal, the MBAT
variants and the Zhang ridge. It prints the protocol's pool (one mean per pair) next to a
per-row pool. `population` (ownruns, testbed) adds a calibration within our fine-tunes, twins
and test-bed stages.

`run_pairs.conformal_intervals` uses a model-weighted pool (`_zhang_v3/`; `_zhang/` has one
mean per model and `_zhang_v2/` every row's error). Each calibration model weighs 1, spread
over its non-missing errors, and the test point weighs 1. A model whose error is the same for
every seed gives one score, its mean, so seed-constant methods keep the rank rule exactly. Of
the methods that use it, only `random + ridge (Zhang)` varies by seed.

The power checks fit nothing and print only:

| Script | Reads | Prints |
|---|---|---|
| `power_detection_floor.py` | fine-tune `report/`, test-bed `truth.csv` | smallest detectable change per budget k |
| `power_detection_bands.py` | the three `_intervals/` folders | detection by true-change band and method, on the pairs where every method has an interval, then on each method's own pairs |
| `power_detection_by_method.py` | the three `_intervals/` folders | detection, wrong direction and width per method, on the same common pair set, then on each method's own pairs |
| `power_flip_strata_testbed.py` | test bed | design effect of flip strata on test-bed pairs |
| `power_flip_strata_finetunes.py` | test bed and fine-tunes | test-bed flip strata used on our fine-tunes |
| `power_flip_strata_efficbench.py` | efficbench matrix, `extended_intervals/pairs.csv` | flip strata on efficbench pairs |
| `power_subject_test.py` | test bed | per-subject drop test against the overall test |

### MBAT inside the tracker

`tracker_mbat.py` and `tracker_mbat_half.py` run `tracker.py` with its question design replaced
by MBAT, the pair study's adaptive method (`pairs/run_intervals.py`): a prior centred on the
parent's ability and V-optimal questions chosen for each checkpoint from its own answers. They
replace `tracker.estimated`, `tracker.learn` and `tracker.follow` when run and leave
`tracker.py` as it is, so the bank regression, the learned correction and the look-back are the
tracker's. They take `tracker.py`'s sources and options and write the same two parquet files.

| Script | Questions per checkpoint | Unbiased check |
|---|---|---|
| `tracker_mbat.py` | k chosen by MBAT | none |
| `tracker_mbat_half.py` | k // 2 chosen by MBAT, then k - k // 2 random, subject-stratified | from the random half |

`paired=1` takes MBAT's change as its prediction for the checkpoint minus its prediction for
the parent on the unasked questions, so the parent's misfit to the item model cancels. The
version that came closest to the tracker's own design is the half design with `paired=1`:

```bash
uv run --group irt --group matrix python scripts/irt/tracker_mbat_half.py team_pro ks=100,200,500 seeds=3 paired=1 name=team_pro_mbathalfpaired
```

Choosing the questions is spread over the available CPUs with forked processes, so on Windows
it runs in one process.

### Score without a parent

`score_confidence.py` estimates a model's MMLU-Pro score when there is no parent to compare with.
How exact it is depends on the number of questions.

```bash
uv run --group irt --group matrix python scripts/irt/score_confidence.py data/raw/own_evals_held_out
```

Mean absolute error of the overall score in points (26 Dec 2026). Nothing was learned from the
tested family, neither from our models nor from public ones:

| Questions | How | our 10 bases | of these above 40% | the same number of random questions |
|---|---|---|---|---|
| 100 | half and half | 1.4 | 2.4 | 3.4 |
| 200 | half and half | 1.3 | 1.9 | 2.2 |
| 1,000 | checked | 0.77 | 0.85 | 0.97 |
| 2,000 | checked | 0.55 | 0.65 | 0.72 |
| 3,000 | checked | 0.45 | 0.48 | 0.57 |
| 4,000 | checked | 0.36 | 0.43 | 0.44 |

**Half and half** (100, 200) averages the bank regression, which reads right and wrong only, and the
option model of `tracker_confidence.py`, with the average of our other scored models in the place of
the parent.

- For the bases above 40% (Qwen2.5 7B, 14B and 72B) the two halves are wrong in opposite ways: with
  their family left out the first reads 14B and 72B 4 to 9 points too low, and the second reads all
  three 5 to 8 points too high, because of the chosen questions. That they cancel is partly luck.
- The bars are too narrow for these: the 80% bar held for 38 to 71%, and once for 96%. Over all
  bases it held for 83% and 85%.
- It was chosen on these same models, which are of four families.

**Checked** (1,000 to 4,000) lets public models that are about as good predict every answer, and
corrects the prediction with the asked questions, which are all random. It has no bias by design.

- The 80% bar held for 80 to 83% of the estimates and the 95% bar for 93 to 97%, and about as often
  for strong models.
- On 180 public models above 40%, with their lineage left out, the error was 0.84 and 0.61 from
  1,000 and 2,000 questions, against 1.14 and 0.77 for random questions. Fifteen of them are above
  55%, where almost no other public model is left to predict from. There it was no better than
  random questions (1.06 and 0.66).
- More questions are what lowers the error further. Four other ways were tried on the four smallest
  bases, and then once on the other six (expected error, from the spread of what is left per
  question):
  - Asking more of the questions on which public models disagree: 4% less error on the small bases,
    but under 1% on the strong ones, and more on Qwen2.5 72B. Not used.
  - Two rounds, where the first 30% of the questions choose the rest, with a second model on top of
    the prediction: 4 to 7% less. Not used, as the model would have to be run twice.
  - How sure the model is of its options: about 1% less on the small bases, nothing on the strong.
  - How far the model was from the other answer, in place of right and wrong: nothing (small bases
    only).

With a parent, `tracker_confidence.py` is off by about 0.4 points from 100 questions. Use it when
there is one.

## Use a teammate's fitted model

Selection is independent of the fitting backend. `cabench.design` uses only NumPy and SciPy;
it can be imported without PyTorch or scikit-learn. The original array functions in `cabench.irt`
remain available as compatibility wrappers. There are two ways to supply a frozen model.

**Parameter adapter**, for Rasch / 2PL / linear-logit MIRT fitted by any library:

```python
from cabench.design import parameter_context, static_design, adaptive_design

ctx = parameter_context(train_theta, item_alpha, item_beta, item_ids=item_ids)
# Prediction is sigmoid(theta @ alpha.T - beta).
# For sigmoid(a * (theta-b)), convert beta=a*b; for Rasch, alpha=ones((Q,1)).
# NumPy arrays must be in response-column order and the same latent coordinates.

static_items = static_design(ctx, k=20, criterion="voptimal")
trajectory = adaptive_design(Y_new, ctx, ks=[10, 20, 50], criterion="voptimal")
for k, items_per_model, theta in trajectory:
    ...

# Optional: use the teammate's ability estimator instead of the default Newton MAP.
ctx["infer"] = teammate_infer
```

**Callback adapter**, retaining a teammate's predictor and inference implementation:

```python
from cabench.design import model_context

ctx = model_context(
    train_theta,
    item_loadings,
    predict=teammate_predict,  # predict(theta, items=None) -> probabilities (models, items)
    infer=teammate_infer,  # infer(responses, items, initial=None) -> theta (models, D)
    embeddings=item_embeddings,  # optional; required only for the anchor selector
    item_ids=item_ids,
)
```

Both callbacks support shared `(k,)` and per-model `(models,k)` item indices. Inference gets
only the selected response array `(models,k)`, never a full response matrix. Keep item
parameters frozen during evaluation. Detach PyTorch tensors and move them to CPU before
converting to NumPy. A context's training abilities must come from that split's training
models; fitting on the full population would invalidate the holdout experiment.

The design contract is rank-one item information `I_i(theta)=w_i(theta)*a_i*a_i.T`, with
fixed loading directions `a_i`. The default `w=p(1-p)` assumes a linear-logit model. For a
different link, pass its correct `information_weights(theta, items=None)` callback returning
nonnegative `(models,items)` weights. Models with ability-dependent information directions
need a further adapter; arbitrary nonlinear IRT is not silently treated as 2PL.
Optional `prior_cov` and positive-semidefinite `target` matrices let the teammate supply
their training prior and V-optimal prediction objective. Match the inference prior and
ability coordinates to these matrices. Default target remains `A.T @ A / Q`.

The notebooks have explicit plug-in cells:

- **05:** supply `contexts=[ctx_for_split_0, ...]`, or replace `build_context`.
- **06:** supply `contexts_by_dim={1: contexts_D1, 2: contexts_D2, ...}`, or replace
  `build_context`. `run_mirt` takes `context_factory` / `contexts_by_dim`; supplied models
  are never refitted. The notebook uses the supplied mapping's available dimensions.
  Paired comparisons use the smallest supplied D and record it in `reference_dims`;
  include D=1 to retain the original unidimensional comparison.
- **07:** supply `contexts` directly. No notebook-06 file is read in this path. Alternatively
  set a validation-chosen `n_dims` and a fitter; the 06 choice file is only a fallback.
- **08:** `irt_08_visualise_methods.ipynb` reads any stage's `predictions.csv` without fitting.
  It provides selector curves, estimator heatmaps, prediction parity / signed-error plots,
  paired differences, and optional static/adaptive item geometry. Its default synthetic
  demo works without previous experiment outputs and is labelled separately from real data.

`run_selection` and `evaluate` take `item_ids` to check model item IDs against the response
column order when both are supplied. Supply these in shared experiments, and use a distinct
output directory per fitted model so result files are not mixed or overwritten. The same
validation-only gp-IRT calibration and paired-record format work with either adapter.
