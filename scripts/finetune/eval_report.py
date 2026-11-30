"""Tables from the evaluation files of scripts/finetune/evaluate.py: accuracy by set, subject
and topic for every model, and each checkpoint's change from its base model (CPU).

    python scripts/finetune/eval_report.py --evals /scratch/$USER/evals \
        --twins /scratch/$USER/evals-twins --out /scratch/$USER/evals/report

Writes into --out:
- models.csv: each model's run, step (fine-tunes) or unit and dose (ablation copies), and base;
- accuracy.csv: model, set, format, level (set, subject, topic or group), name, n and accuracy;
- changes.csv: each checkpoint or copy against its base model on the same questions: n, both
  accuracies, the change with a 95% interval, how many answers changed, McNemar's exact p and
  the Benjamini-Hochberg q over the names within one (model, set, format, level);
- repeats.csv: each fine-tuning checkpoint (in the base columns) against a repeat of it on the
  same questions, in changes.csv's columns: the same step of a run whose run.json matches apart
  from name, seed and GPU count (another seed: the order of the examples), and with --twins a
  retrained twin (same recipe and seed, so only the GPU's rounding differs). They show how far
  two runs of one recipe drift apart by chance;
- letters.csv: in the exam format, the share of answers on each model's most common option;
- checks.csv: per model and set, the accuracy, GPU and reuse check from evaluate.py's .json
  files, and for MMLU-Pro the leaderboard's score (--leaderboard) and the difference.
With --json, each table is also written as {rows, meta} JSON for the results page, with
accuracies in percent and changes in percentage points, and this script's code in meta.

Questions that a fine-tuning dataset copies (<evals>/contamination/*.csv, from
contamination.py) are left out of every table, for every model, so all models are compared on
the same questions. For the ablation copies, the MMLU-Pro questions that picked their units
are left out too; they are scored on all of MMLU-Pro, like their base, so that every question
is computed the same way for both (cabench.evaluation.PrefixReuse).

The interval is the paired normal one: with b questions only the base gets right and c only
the checkpoint, of n, the change is (c - b) / n with variance ((b + c) / n - change^2) / n.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cabench.change import bh_q, paired

FILES = ("mmlu_pro-exam", "mmlu_pro-training", "mmlu-exam", "mmlu-training", "medmcqa-exam",
         "medmcqa-training", "medqa-exam", "medqa-training", "pubmedqa-exam",
         "pubmedqa-training", "gsm8k-generate")
# MMLU's subcategories, as in the benchmark's own categories.py.
MMLU_SUBCATEGORY = {
    "abstract_algebra": "math", "anatomy": "health", "astronomy": "physics",
    "business_ethics": "business", "clinical_knowledge": "health", "college_biology": "biology",
    "college_chemistry": "chemistry", "college_computer_science": "computer science",
    "college_mathematics": "math", "college_medicine": "health", "college_physics": "physics",
    "computer_security": "computer science", "conceptual_physics": "physics",
    "econometrics": "economics", "electrical_engineering": "engineering",
    "elementary_mathematics": "math", "formal_logic": "philosophy", "global_facts": "other",
    "high_school_biology": "biology", "high_school_chemistry": "chemistry",
    "high_school_computer_science": "computer science",
    "high_school_european_history": "history", "high_school_geography": "geography",
    "high_school_government_and_politics": "politics",
    "high_school_macroeconomics": "economics", "high_school_mathematics": "math",
    "high_school_microeconomics": "economics", "high_school_physics": "physics",
    "high_school_psychology": "psychology", "high_school_statistics": "math",
    "high_school_us_history": "history", "high_school_world_history": "history",
    "human_aging": "health", "human_sexuality": "culture", "international_law": "law",
    "jurisprudence": "law", "logical_fallacies": "philosophy",
    "machine_learning": "computer science", "management": "business", "marketing": "business",
    "medical_genetics": "health", "miscellaneous": "other", "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy", "nutrition": "health", "philosophy": "philosophy",
    "prehistory": "history", "professional_accounting": "other", "professional_law": "law",
    "professional_medicine": "health", "professional_psychology": "psychology",
    "public_relations": "politics", "security_studies": "politics", "sociology": "culture",
    "us_foreign_policy": "politics", "virology": "health", "world_religions": "philosophy",
}
MULTIMEDQA_MMLU = {"anatomy", "clinical_knowledge", "college_biology", "college_medicine",
                   "medical_genetics", "professional_medicine"}


def load_models(evals: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(evals.glob("*/model.json")):
        m = json.loads(f.read_text())
        r = m.get("lineage_row") or {}
        folder = Path(m["lineage"]).parent if m.get("lineage") else None
        run = folder.name if folder else None
        if run == "variants":
            run = "ablation"
        base_repo = r.get("base_repo") or m["repo"]
        rows.append({"model": m["key"], "run": run, "step": r.get("step"),
                     "unit": r.get("unit"), "selection": r.get("selection"),
                     "dose": r.get("dose"), "base": base_repo.split("/")[-1].lower() + "-base",
                     "is_base": not m.get("lineage"), "dataset": r.get("dataset"),
                     "seed": r.get("seed"), "recipe_id": recipe_id(folder) if folder else None})
    return pd.DataFrame(rows)


def recipe_id(run: Path) -> str | None:
    """A short hash of a fine-tuning run's base, data and settings apart from the seed and the
    GPU count (which older runs did not record), the same for runs that differ only in seed;
    None without a run.json (the ablation copies)."""
    f = run / "run.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    settings = {k: v for k, v in r["settings"].items() if k not in ("seed", "gpus")}
    key = json.dumps([r["base"], r["data"], settings], sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def read_results(folder: Path, models, skip) -> dict:
    """{(model, file): per-question results} for each of the models' result files in folder,
    without the questions that skip(model, set) returns."""
    results = {}
    for model in models:
        for name in FILES:
            f = folder / model / f"{name}.parquet"
            if f.exists():
                df = pd.read_parquet(f)
                df["question_id"] = df.question_id.astype(str)
                df = df[~df.question_id.isin(skip(model, name.split("-")[0]))]
                if "pred" not in df:  # GSM8K: compare the numbers given
                    df["pred"] = df.extracted.fillna("")
                results[model, name] = df.reset_index(drop=True)
    return results


def compare(first: pd.DataFrame, second: pd.DataFrame, set_name: str) -> list[dict]:
    """The second model against the first on the questions both answered, at every level, with
    cabench.change.paired (the first model in its base columns)."""
    joined = first.merge(second, on="question_id", suffixes=("_base", ""))
    rows = []
    for level, label, mask in levels(joined, set_name):
        j = joined[mask]
        rows.append({"level": level, "name": label,
                     **paired(j.correct_base.to_numpy(), j.correct.to_numpy(),
                              j.pred_base.to_numpy(), j.pred.to_numpy())})
    return rows


def seed_pairs(models: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(checkpoint, "seed k", the same step of the run with the same recipe_id and seed k), with
    each run paired to the one of the lowest seed in its recipe."""
    out = []
    for _, runs in models[models.recipe_id.notna()].groupby("recipe_id"):
        lowest = runs.seed.min()
        first = runs[runs.seed == lowest].set_index("step").model
        for m in runs[runs.seed != lowest].itertuples():
            if m.step in first.index:
                out.append((first[m.step], f"seed {int(m.seed)}", m.model))
    return out


def levels(df: pd.DataFrame, set_name: str) -> list[tuple[str, str, np.ndarray]]:
    """(level, name, mask) for the whole set, each subject, and the set's own groupings."""
    out = [("set", "all", np.ones(len(df), bool))]
    out += [("subject", s, (df.subject == s).to_numpy()) for s in sorted(df.subject.unique())]
    if set_name == "mmlu_pro":
        out += [("topic", t, (df.topic == t).to_numpy()) for t in sorted(df.topic.unique())]
    if set_name == "mmlu":
        unmapped = set(df.subject) - set(MMLU_SUBCATEGORY)
        if unmapped:
            raise ValueError(f"MMLU subjects without a subcategory: {sorted(unmapped)}")
        groups = df.subject.map(MMLU_SUBCATEGORY)
        out += [("group", g, (groups == g).to_numpy()) for g in sorted(groups.unique())]
        multimedqa = df.subject.isin(MULTIMEDQA_MMLU).to_numpy()
        if multimedqa.any():
            out.append(("group", "MultiMedQA six", multimedqa))
    if set_name == "medmcqa":
        out += [("group", "trained specialties", (df.subject != "Dental").to_numpy()),
                ("group", "Dental (not trained)", (df.subject == "Dental").to_numpy())]
    return [(lv, name, mask) for lv, name, mask in out if mask.any()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--twins", type=Path,
                   help="evaluations of retrained twins of checkpoints in --evals (same recipe, "
                        "seed and step), in folders of the same names: compared in repeats.csv")
    p.add_argument("--contamination", type=Path,
                   help="folder of contamination.py's tables (default <evals>/contamination)")
    p.add_argument("--targeting", type=Path,
                   default=Path("configs/ablation/mmlu_pro_targeting.csv"),
                   help="MMLU-Pro questions that picked the ablated units: left out for them")
    p.add_argument("--leaderboard", type=Path,
                   help="CSV of model, leaderboard_pct: the leaderboard's MMLU-Pro for the bases")
    p.add_argument("--json", action="store_true",
                   help="also write each table as {rows, meta} JSON, in percent and points")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    models = load_models(a.evals)
    ablated = set(models.model[models.run == "ablation"])
    targeting = set(pd.read_csv(a.targeting).question_id.astype(str)) if ablated else set()
    tables = sorted((a.contamination or a.evals / "contamination").glob("*.csv"))
    if not tables:
        print("no contamination tables: no questions are left out")
    contamination = pd.concat([pd.read_csv(f, dtype={"question_id": str}) for f in tables]
                              or [pd.DataFrame(columns=["set", "question_id"])],
                              ignore_index=True)
    copied = {s: set(g.question_id) for s, g in contamination.groupby("set")}

    def skip(model: str, set_name: str) -> set:
        """Copied questions, and for the ablation copies the MMLU-Pro questions that picked
        their units (scored on all of MMLU-Pro, like their base, but read on the rest)."""
        drop = copied.get(set_name, set())
        return drop | targeting if model in ablated and set_name == "mmlu_pro" else drop

    results = read_results(a.evals, models.model, skip)
    acc, changes, letters = [], [], []
    for (model, name), df in results.items():
        set_name, fmt = name.split("-")
        ok = df.correct.to_numpy()
        for level, label, mask in levels(df, set_name):
            acc.append({"model": model, "set": set_name, "format": fmt, "level": level,
                        "name": label, "n": int(mask.sum()), "accuracy": ok[mask].mean()})
        if fmt == "exam":
            share = df.pred.value_counts(normalize=True)
            letters.append({"model": model, "set": set_name, "top_option": int(share.index[0]),
                            "share": share.iloc[0]})
    for m in models[~models.is_base].itertuples():
        for name in FILES:
            if (m.model, name) in results and (m.base, name) in results:
                set_name, fmt = name.split("-")
                changes += [{"model": m.model, "run": m.run, "step": m.step, "unit": m.unit,
                             "selection": m.selection, "dose": m.dose, "base": m.base,
                             "set": set_name, "format": fmt, **row}
                            for row in compare(results[m.base, name], results[m.model, name],
                                               set_name)]
    # Where each repeat's results are, and (checkpoint, kind of repeat, the repeat's key) pairs.
    sources = [(results, seed_pairs(models))]
    if a.twins:
        twins = load_models(a.twins)
        same = models.set_index("model")[["recipe_id", "seed", "step"]]
        for t in twins.itertuples():
            if t.model not in same.index or same.loc[t.model].tolist() != [t.recipe_id, t.seed,
                                                                          t.step]:
                raise ValueError(f"{t.model} in --twins has no model of the same name, recipe, "
                                 "seed and step in --evals")
        sources.append((read_results(a.twins, twins.model, skip),
                        [(t, "twin", t) for t in twins.model]))
    repeats = []
    for theirs, pairs in sources:
        for model, kind, other in pairs:
            for name in FILES:
                if (model, name) in results and (other, name) in theirs:
                    set_name, fmt = name.split("-")
                    repeats += [{"model": model, "repeat": kind, "repeat_model": other,
                                 "set": set_name, "format": fmt, **row}
                                for row in compare(results[model, name], theirs[other, name],
                                                   set_name)]
    changes, repeats = pd.DataFrame(changes), pd.DataFrame(repeats)
    if len(changes):
        changes["q"] = changes.groupby(["model", "set", "format", "level"]).p.transform(bh_q)
    if len(repeats):
        repeats["q"] = (repeats.groupby(["model", "repeat", "set", "format", "level"]).p
                        .transform(bh_q))
    acc, letters = pd.DataFrame(acc), pd.DataFrame(letters)
    checks = run_checks(a.evals, models, a.leaderboard)
    a.out.mkdir(parents=True, exist_ok=True)
    models.to_csv(a.out / "models.csv", index=False)
    acc.to_csv(a.out / "accuracy.csv", index=False)
    changes.to_csv(a.out / "changes.csv", index=False)
    repeats.to_csv(a.out / "repeats.csv", index=False)
    letters.to_csv(a.out / "letters.csv", index=False)
    checks.to_csv(a.out / "checks.csv", index=False)
    left_out = {s: len(q) for s, q in copied.items()}
    if a.json:
        meta = [
            {"label": "eval_report.py", "value": Path(__file__).read_text(), "type": "code",
             "lang": "python"},
            {"label": "Input", "value": f"per-question results of {len(models)} models, "
             f"{len(results)} files, from scripts/finetune/evaluate.py "
             "(src/cabench/evaluation.py)"
             + (f", and of retrained twins in {a.twins}" if a.twins else "")},
            {"label": "Left out", "value": f"questions a training set copies {left_out}; "
             "for the ablation copies, also the MMLU-Pro questions that picked their units"},
            {"label": "Made", "value": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")},
        ]
        for name, df in {"models": models, "accuracy": in_points(acc),
                         "changes": in_points(changes), "repeats": in_points(repeats),
                         "checks": checks, "letters": in_points(letters)}.items():
            write_json(a.out / f"{name}.json", df, meta)
    print(f"{len(models)} models, {len(results)} result files, {len(changes)} comparisons, "
          f"{len(repeats)} against repeats; left out as copied: {left_out}")


def in_points(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracies in percent and changes in percentage points, rounded for the page."""
    df = df.copy()
    for col, new in (("accuracy", "pct"), ("base_accuracy", "base_pct"), ("change", "change_pts"),
                     ("low", "low_pts"), ("high", "high_pts"),
                     ("answers_changed", "changed_pct"), ("share", "share_pct")):
        if col in df:
            df[new] = (100 * df.pop(col)).round(2)
    return df


def run_checks(evals: Path, models: pd.DataFrame, leaderboard: Path | None) -> pd.DataFrame:
    """Per model and set: accuracy, GPU and the reuse check from the .json beside each result;
    for MMLU-Pro in the exam format, also the leaderboard's score and the difference."""
    rows = []
    for model in models.model:
        for f in sorted((evals / model).glob("*-*.json")):
            d = json.loads(f.read_text())
            checked = d.get("reuse_checked", 0)
            rows.append({"model": model, "set": d["set"], "format": d["format"],
                         "questions": d["questions"], "pct": round(100 * d["accuracy"], 2),
                         "gpu": d.get("gpu"), "seconds_per_question": d["seconds_per_question"],
                         "reuse_checked": checked or None,
                         "reuse_same_pct": (round(100 * d["reuse_same_answer"] / checked, 1)
                                            if checked else None)})
    checks = pd.DataFrame(rows)
    if leaderboard is not None and len(checks):
        board = pd.read_csv(leaderboard)[["model", "leaderboard_pct"]]
        checks = checks.merge(board, on="model", how="left")
        exam = (checks.set == "mmlu_pro") & (checks.format == "exam")
        checks.loc[~exam, "leaderboard_pct"] = None
        checks["diff_pts"] = (checks.pct - checks.leaderboard_pct).round(2)
    return checks


def write_json(path: Path, df: pd.DataFrame, meta: list) -> None:
    """{rows, meta} with nulls for missing values (JSON has no NaN)."""
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    path.write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False))


if __name__ == "__main__":
    main()
