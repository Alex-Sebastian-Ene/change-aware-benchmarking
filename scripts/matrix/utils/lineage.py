"""Parent model and training step of local checkpoints, from the lineage.csv beside them.

The ablation and fine-tuning scripts write <dir>/lineage.csv with one row per saved model at
<dir>/<name>/model. A row's model_repo and model_id are the matrix's model_id and
model_revision. Fine-tuning rows name the checkpoint's parent (parent_repo: the base model
for the first checkpoint, the previous checkpoint after that) and its step; ablation rows
name only the base model it was cut from (base_repo) and have no step.

ingest_own.py copies a run's row to <data>/lineage/<model_revision>.csv, and build_tables.py
reads every file there, so the models table gets parent_model and checkpoint_step.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FILENAME = "lineage.csv"
KEY = ["model_id", "model_revision"]  # matrix names of lineage's model_repo, model_id
# The scripts put lineage.csv two folders above the model (<dir>/lineage.csv for
# <dir>/<name>/model). If they change, update this with them.
SEARCH_LEVELS = 2


def read_lineage(path: Path) -> pd.DataFrame:
    """A lineage table as text, with only "" read as missing."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    missing = {"model_repo", "model_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} isn't a lineage table: no {sorted(missing)} column")
    return df


def find_row(model_path: str | Path, model_sha: str) -> tuple[Path, pd.DataFrame] | None:
    """The nearest lineage.csv above `model_path` with a row for `model_sha`, and that row."""
    for folder in list(Path(model_path).parents)[:SEARCH_LEVELS]:
        path = folder / FILENAME
        if path.is_file():
            df = read_lineage(path)
            row = df[df["model_id"] == model_sha]
            if len(row):
                return path, row.drop_duplicates()
    return None


def to_models(lineage: pd.DataFrame) -> pd.DataFrame:
    """model_id, model_revision, parent_model, checkpoint_step: one row per lineage model.

    parent_model is parent_repo where the table has one, else base_repo. checkpoint_step is
    step, left empty for ablation copies. Raises ValueError if a model has two different
    entries.
    """

    def column(name: str) -> pd.Series:
        return lineage[name] if name in lineage else pd.Series(pd.NA, index=lineage.index)

    out = pd.DataFrame(
        {
            "model_id": lineage["model_repo"],
            "model_revision": lineage["model_id"],
            "parent_model": column("parent_repo").fillna(column("base_repo")),
            "checkpoint_step": pd.to_numeric(column("step"), errors="raise").astype("Int64"),
        }
    ).drop_duplicates()
    clash = out[out.duplicated(KEY, keep=False)]
    if len(clash):
        first = clash.iloc[0]
        raise ValueError(
            f"{first['model_id']}@{first['model_revision'][:12]} has different lineage entries: "
            f"{clash[['parent_model', 'checkpoint_step']].to_dict('records')}"
        )
    return out.reset_index(drop=True)


def read_store(data: Path, extra: list[Path] = ()) -> pd.DataFrame:
    """to_models() over <data>/lineage/*.csv plus any `extra` lineage tables."""
    paths = sorted((Path(data) / "lineage").glob("*.csv")) + [Path(p) for p in extra]
    if not paths:
        return pd.DataFrame(columns=[*KEY, "parent_model", "checkpoint_step"])
    return to_models(pd.concat([read_lineage(p) for p in paths], ignore_index=True))
