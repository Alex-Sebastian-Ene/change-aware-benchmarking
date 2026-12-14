"""Confidence in each answer, for every scored model, from the stored option log-likelihoods.

    python scripts/finetune/confidence.py --scores /scratch/$USER/evals \
        --out /scratch/$USER/evals/confidence

Reads every `<scores>/<model>/<set>-<format>.parquet` written by evaluate.py, and the ablation
test bed's `<model>/<set>.parquet` (exam format), skipping files without option
log-likelihoods (GSM8K's generated answers). Writes into --out:
- answers.parquet: one row per model, set, format and question, with the question, the
  right and the picked option, whether it was right, and the confidence measures of
  cabench.confidence (p_pred, p_answer, p_max, margin, entropy, entropy_norm, brier,
  log_mass);
- summary.csv: one row per model, set and format, with the number of questions, accuracy,
  mean confidence in the picked option, expected calibration error (10 bins), and the means
  of p_answer, margin, entropy_norm, brier and the share of probability on the options.

Nothing is recomputed on a GPU: this only reads the scores. The table is rebuilt whole on
each run, written under a temporary name and renamed when complete.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cabench.confidence import CONFIDENCE_COLUMNS, calibration, option_confidence

NEEDED = {"question_id", "answer", "pred", "correct", "ll"}
SCHEMA = pa.schema([
    ("model", pa.string()), ("set", pa.string()), ("format", pa.string()),
    ("question_id", pa.string()), ("subject", pa.string()), ("topic", pa.string()),
    ("answer", pa.int16()), ("pred", pa.int16()), ("correct", pa.bool_()),
    ("n_options", pa.int8()),
    *[(c, pa.float32()) for c in CONFIDENCE_COLUMNS if c != "n_options"],
])


def score_files(root: Path) -> list[tuple[str, str, str, Path]]:
    """(model, set, format, path) for each score file with option log-likelihoods."""
    found = []
    for path in sorted(root.glob("*/*.parquet")):
        if not NEEDED <= set(pq.read_schema(path).names):
            continue
        name, _, fmt = path.stem.partition("-")
        found.append((path.parent.name, name, fmt or "exam", path))
    return found


def answers(model: str, name: str, fmt: str, path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    conf = option_confidence(df.ll, df.pred, df.answer)
    out = pd.DataFrame({
        "model": model, "set": name, "format": fmt,
        "question_id": df.question_id.astype(str).to_numpy(),
        "subject": df["subject"].to_numpy() if "subject" in df else None,
        "topic": df["topic"].to_numpy() if "topic" in df else None,
        "answer": df.answer.to_numpy(), "pred": df.pred.to_numpy(),
        "correct": df.correct.to_numpy(),
    })
    return pd.concat([out, conf], axis=1)


def summarise(model: str, name: str, fmt: str, rows: pd.DataFrame) -> dict:
    stats = calibration(rows.p_pred, rows.correct)
    return {"model": model, "set": name, "format": fmt, **stats,
            **{f"mean_{c}": float(rows[c].mean())
               for c in ("p_answer", "margin", "entropy_norm", "brier")},
            "mean_mass": float(np.exp(rows.log_mass).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", type=Path, required=True, action="append",
                   help="folder of per-model score folders (repeatable)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    files = [f for root in a.scores for f in score_files(root)]
    if not files:
        raise SystemExit(f"no score files with option log-likelihoods under {a.scores}")
    a.out.mkdir(parents=True, exist_ok=True)
    partial = a.out / "answers.parquet.partial"
    summary = []
    with pq.ParquetWriter(partial, SCHEMA, compression="zstd") as writer:
        for i, (model, name, fmt, path) in enumerate(files, 1):
            rows = answers(model, name, fmt, path)
            writer.write_table(pa.Table.from_pandas(rows, schema=SCHEMA, preserve_index=False))
            summary.append(summarise(model, name, fmt, rows))
            if i % 100 == 0 or i == len(files):
                print(f"{i}/{len(files)} files", flush=True)
    partial.replace(a.out / "answers.parquet")
    table = pd.DataFrame(summary)
    table.round(4).to_csv(a.out / "summary.csv", index=False)
    print(json.dumps({"files": len(files), "models": table.model.nunique(),
                      "answers": int(table.questions.sum())}))


if __name__ == "__main__":
    main()
