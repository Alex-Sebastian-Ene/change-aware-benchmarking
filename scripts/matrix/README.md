# Response Matrix

Utilities for turning per-question LLM evaluation results into a long response
table and per-benchmark wide matrices (spec v1). MMLU-Pro, MuSR and GPQA are
wired up end to end, for Open LLM Leaderboard runs and for own runs
(`ingest_own.py`). The tasks and metric of each benchmark are listed in
`BENCHMARKS` in `utils/ingest.py`.

GPQA's three leaderboard subsets are three benchmarks, `leaderboard_gpqa_diamond`
(198 questions), `leaderboard_gpqa_main` (448) and `leaderboard_gpqa_extended`
(546). They are nested, so combining them would count a question up to three
times. Download them with `--tasks gpqa`.

## Pipeline

```
download_details.py   Hub details  ->  <raw>/<org>__<name>/*.parquet + manifest.json
ingest_public.py      one model    ->  <data>/long/<benchmark>/<run_id>.parquet
build_tables.py       long table   ->  <data>/items.parquet, models.parquet, matrices/*.parquet
```

The long table is the source of truth. `items.parquet`, `models.parquet` and
the matrices are derived from it: rerun `build_tables.py` after every ingest
and never edit those outputs by hand.

## Setup

These scripts live in `scripts/matrix/` of the `change-aware-benchmarking`
repo and run on any machine with Python, uv and internet access: a laptop or
the Iridis HPC cluster. Run every command below from the repository root.
Python puts the script's own folder on `sys.path`, so `utils` (in
`scripts/matrix/utils/`) is found automatically when you run a script by
path. To import `utils` from your own code or a notebook, first add
`scripts/matrix` to `sys.path`.

The extra dependencies (`pyarrow`, `datasets`, `huggingface_hub`,
`transformers` and `pyyaml`) are in the opt-in `matrix` dependency group of
`pyproject.toml`. Install them with:

```bash
uv sync --group matrix
```

The Open LLM Leaderboard details datasets are gated, so you need a Hugging
Face token. Accept the dataset terms on the Hub, then run
`uv run hf auth login` once. The token is saved in the Hugging Face cache
folder (`$HF_HOME` if you set it, otherwise `~/.cache/huggingface`).

### Extra steps on Iridis

Skip this section when you run locally.

- Your home directory quota is too small for uv's package cache and the
  Hugging Face cache. Point both at scratch before you run anything, for
  example in your `~/.bashrc`:

  ```bash
  export UV_CACHE_DIR=/scratch/$USER/uv-cache
  export HF_HOME=/scratch/$USER/hf_cache
  ```

- All three scripts need internet access to the Hugging Face Hub, so run
  them on a login node, not a compute node.
- Keep raw downloads and the data store on scratch, for example
  `/scratch/$USER/leaderboard_raw` and `/scratch/$USER/data`.

## Typical run

Locally, use the repo's git-ignored `data/` folders:

```bash
RAW=data/raw/leaderboard
DATA=data/processed
```

On Iridis, use scratch:

```bash
RAW=/scratch/$USER/leaderboard_raw
DATA=/scratch/$USER/data
```

Then:

```bash
uv run --group matrix python scripts/matrix/download_details.py Qwen/Qwen2.5-0.5B meta-llama/Llama-3.2-1B --out $RAW
uv run --group matrix python scripts/matrix/ingest_public.py $RAW/Qwen__Qwen2.5-0.5B     --data $DATA
uv run --group matrix python scripts/matrix/ingest_public.py $RAW/meta-llama__Llama-3.2-1B --data $DATA
uv run --group matrix python scripts/matrix/build_tables.py --data $DATA --raw $RAW
uv run --group matrix python scripts/check_schema.py $DATA
```

`scripts/check_schema.py` is the batch schema check (no duplicate keys, row
counts match each run's config, every ID resolves). Run it after every ingest.

---

## Command-line scripts

### `download_details.py`

Downloads the raw per-question details for one or more models from the Open
LLM Leaderboard (`open-llm-leaderboard/<org>__<name>-details` on the Hub).

```bash
uv run --group matrix python scripts/matrix/download_details.py MODEL [MODEL ...] --out OUT [--tasks FRAG [FRAG ...] | --tasks all]
```

| Argument  | Meaning |
|-----------|---------|
| `MODEL`   | Hub model name(s), e.g. `Qwen/Qwen2.5-0.5B`. |
| `--out`   | Output folder (required). Each model gets `<out>/<org>__<name>/`. |
| `--tasks` | Keep only task configs whose name contains one of these fragments (default `mmlu_pro`), or `all`. |

It writes:

- one Parquet file per task config, named `<org>__<name>__<task>.parquet`;
- a `manifest.json` that records, for each config, the split it used and every
  split that exists. `ingest_public.py` needs this file. Entries from earlier
  downloads are kept, so you can download one task at a time. If an older version
  of the script dropped an entry, rerunning it for that task restores the entry.

The script uses the `latest` split when there is one, and otherwise the newest
timestamped split. It skips files that already exist, so you can rerun it
safely. A model with no details repo is reported and skipped. At the end it
prints the columns and first row of one file so you can check them.

### `ingest_public.py`

Converts one model's download into one long-table file per benchmark. A
benchmark made of several tasks (MuSR's three subtasks) goes into one file.

```bash
uv run --group matrix python scripts/matrix/ingest_public.py MODEL_DIR --data DATA \
    [--benchmark leaderboard_mmlu_pro leaderboard_musr leaderboard_gpqa_diamond ...]
```

| Argument      | Meaning |
|---------------|---------|
| `MODEL_DIR`   | One model's folder from `download_details.py`. |
| `--data`      | Parquet store root. Output goes to `<data>/long/<benchmark>/<run_id>.parquet`. |
| `--benchmark` | Keys of `BENCHMARKS` to ingest (default `leaderboard_mmlu_pro`). Each needs its task files downloaded. |

What it does:

- Fetches the run's `results_<timestamp>.json` from the Hub and caches it in
  `MODEL_DIR`. That file supplies `benchmark_version`, `model_revision` and
  `harness_commit`.
- Reads each task's rows with `read_records` from `utils/ingest.py`, the same
  code `ingest_own.py` uses, so public and own rows of an item get the same
  `item_id` (see `scripts/matrix/utils/item_id.py`) and are scored the same way.
- Sets `correct` from the benchmark's metric (`acc` for MMLU-Pro, `acc_norm` for
  MuSR and GPQA), and `logprob` from the log-likelihood of the gold option. Sets
  `pred` to the letter of the option that metric picks: the highest
  log-likelihood for `acc`, the highest per character of the scored string for
  `acc_norm` (GPQA scores the labels `(A)` to `(D)`, see `SCORED_CHOICES`).
- Refuses tasks of one benchmark that come from different leaderboard runs or
  report different versions.
- Loads the model's tokenizer at that revision to count `prompt_tokens`.
  `gen_tokens` is 0, because this is a log-likelihood task.
- Removes duplicate questions, meaning items whose question and options are
  identical. It keeps the one with the lowest source index (`question_id` for
  MMLU-Pro, the row's `doc_id` for MuSR and GPQA).

The `run_id` is `public_<org>__<name>_<timestamp>`. `config_id` is currently
the placeholder `openllm_v2_public`. It matches no config file, so the schema
check (`scripts/check_schema.py`) skips the config and row-count checks for
rows with `source == "public"`.

### `build_tables.py`

Regenerates the side tables and wide matrices from the long table.

```bash
uv run --group matrix python scripts/matrix/build_tables.py --data DATA --raw RAW
```

| Argument | Meaning |
|----------|---------|
| `--data` | Parquet store root containing `long/`. Outputs are written here. |
| `--raw`  | The `download_details.py` output folder, used to rebuild the items table from the published questions. |
| `--lineage` | Optional `lineage.csv` tables to read besides `DATA/lineage/`, for runs ingested before `ingest_own.py` saved lineage. |

| Output | Contents |
|--------|----------|
| `items.parquet` | One row per item: `item_id`, `benchmark`, `benchmark_version`, `subtask`, `source_index`, `answer_key`, `ref_prompt_tokens`. |
| `models.parquet` | One row per `(model_id, model_revision)`: `family`, `params_b` and `parent_model` come from the leaderboard summary dataset `open-llm-leaderboard/contents` for public models, including their own runs at the same revision. For local checkpoints, `parent_model` and `checkpoint_step` come from their lineage (see `docs/eval-pipeline.md`, Part 6). `source` is `public` for a model with any public rows, even if we ran it too, and `own` otherwise. `split` is left empty. |
| `matrices/<benchmark>__<config_id>.parquet` | Rows are `model_id@model_revision` and columns are `item_id` in items-table order. Values are `1.0`, `0.0` or `NaN`. `NaN` means there was no response and is never 0. |

For each model and config, the earliest run (by `timestamp`) is canonical.
Later runs are repeats that serve as a noise reference, and they do not
become matrix rows.

The script exits with an error in any of these cases:

- a `model_revision` is missing;
- a benchmark isn't in `BENCHMARKS` (`utils/ingest.py`), or its task files
  haven't been downloaded (the items come from the published questions);
- a long-table `item_id` is not in the items table.

---

## `utils/` library

Importable helpers in `scripts/matrix/utils/`, shared by the scripts, and the
starting point for ingesting our own lm-eval runs. The examples below assume
`scripts/matrix` is on `sys.path`, for example:

```python
import sys
sys.path.insert(0, "scripts/matrix")   # from the repository root
```

### `utils/item_id.py`: stable item IDs

```python
from utils.item_id import make_item_id, item_key, normalise, find_collisions

iid = make_item_id("leaderboard_mmlu_pro", "1.0", question, options)
```

`item_id` is the first 16 hex characters of the SHA-256 of
`benchmark | benchmark_version | question | choice_1 | ... | choice_n`. Before
hashing, the question and each choice are normalised: Unicode NFC, whitespace
collapsed, ends stripped. For free-response items, pass `choices=None`.

The choices are normally in the order shown to the model. GPQA is the
exception: lm-eval shuffles its answers with a random state that depends on the
harness run, and the leaderboard details contain up to three shuffles of the
same diamond and extended questions. So GPQA's extractor orders the choices as
the gold answer first, then the rest sorted by normalised text. Its
`answer_key` is always `A`, and `pred` is mapped into that order
(`CHOICE_ORDER`), so `pred == answer_key` exactly when the answer is correct.

- `item_key(...)` returns the string that gets hashed. It is useful for
  debugging.
- `find_collisions(pairs)` takes `(item_key, item_id)` pairs and returns any ID
  that maps to more than one distinct key.

Every producer of item IDs must use this module, so that public and own runs
line up.

### `utils/schema.py`: Arrow schemas

Defines `LONG`, `MODELS` and `ITEMS` (with nullability), `SCHEMA_VERSION = 1`,
and the allowed values in `ALLOWED`.

```python
from utils.schema import LONG, conform
import pyarrow.parquet as pq

table = conform(df, LONG, "long")     # name is "long", "models" or "items"
pq.write_table(table, path)
```

`conform` reorders the columns and casts them to the schema. It raises an
error on missing or extra columns, on values outside `ALLOWED`, or on a null
`correct`. It never guesses.

### `utils/config.py`: pinned harness configs

```python
from utils.config import config_id, load_config, register

path = "configs/harness/mmlu_pro-<hash12>.yaml"
cid = config_id(path)      # SHA-256 of the file bytes (CRLF -> LF), 64 hex chars
cfg = load_config(path)    # parsed dict, plus cfg["_config_id"]
register(path, "configs/harness/registry.tsv")
```

- The config format and ID rules are those of the pinned harness,
  `cabench.harness.pins` (see `configs/harness/README.md`); this module
  delegates to it, so the matrix tables and the harness manifests carry the
  same `config_id`.
- `config_id` hashes the file bytes, so any edit, even a comment, gives a new
  ID. The filename must end in the first 12 hex characters of that hash, so a
  config edited in place fails to load. Copy it to a new file instead.
- `load_config` validates the file with `cabench.harness.pins.load_config`. It
  also rejects files that still contain `TBD`, `TODO` or `FILL_ME`, unless you
  pass `allow_unpinned=True`.
- `register` appends `config_id<TAB>filename` to a registry file. It raises an
  error if a registered file has since changed.

### `utils/ingest.py`: our own lm-eval runs

Converts an lm-eval `--log_samples` file (`samples_<task>_<timestamp>.jsonl`)
into long-table rows and items-table rows.

```python
from datetime import datetime
from utils.ingest import read_samples
from utils.schema import LONG, ITEMS, conform

long_df, items_df = read_samples(
    "samples_leaderboard_mmlu_pro_2026-10-17T12-00-00.jsonl",
    task="leaderboard_mmlu_pro", benchmark="leaderboard_mmlu_pro", benchmark_version="1.0",
    run_id="own_...", source="own", model_id="org/name", model_revision="<sha>",
    config_id=cid, harness_commit="<lm-eval sha>", metric="acc",
    timestamp=datetime.fromisoformat(manifest["runtime"]["utc_time"]),
    count_tokens=lambda s: len(tok(s, add_special_tokens=False)["input_ids"]),
)
table = conform(long_df, LONG, "long")
```

- `metric` selects the column that becomes `correct`. A metric in
  `GEN_METRICS` (`exact_match`, `prompt_level_strict_acc`) marks the task as
  generative: `logprob` is null, `pred` is the generated text, and
  `gen_tokens` is counted. Otherwise the task is treated as log-likelihood.
- `timestamp` is required and must have a timezone. Pass the time of the run,
  for example `runtime.utc_time` from the run's `manifest.json`, not the time
  of ingest: the earliest run becomes the matrix row, so the wrong time can
  change which run is used.
- Each benchmark needs an extractor in `EXTRACTORS`, mapping `doc` to
  `(question, choices, answer_key, subtask, source_index)`. `source_index` is
  the item's index in the dataset (`question_id` for MMLU-Pro), or None to use
  the record's `doc_id` (MuSR). `EXTRACTORS` is keyed by lm-eval task name, so
  MuSR has one per subtask. Check the `doc` fields at the pinned harness commit
  before you add others, then add the benchmark to `BENCHMARKS`. If its
  `doc_to_target` is the answer text, add its tasks to `TEXT_TARGET_TASKS` too.
  If `doc_to_choice` isn't the extractor's choices, add the task to
  `SCORED_CHOICES` (for `acc_norm`); if the extractor reorders the choices, add
  it to `CHOICE_ORDER` (for `pred`). GPQA uses both.
- Questions with the same text and options get the same `item_id`. Only the
  one with the lowest `source_index` is kept, so a run has one row per item.
- If you leave out `count_tokens`, `prompt_tokens` is null and `gen_tokens`
  is 0.

### `utils/matrix.py`: long table to wide matrix

```python
from utils.matrix import build_wide, build_all, split_canonical

wide = build_wide(long_df, items_df, "leaderboard_mmlu_pro", cid)
all_matrices = build_all(long_df, items_df)    # {(benchmark, config_id): DataFrame}
canon, repeats = split_canonical(long_df)      # canonical runs vs repeat runs
```

This module follows the same rules as `build_tables.py`: one matrix per
`(benchmark, config_id)`, the earliest run canonical, and `NaN` for no
response. It also raises an error on duplicate `(run_id, item_id)` keys and on
item IDs that are not in the items table.
