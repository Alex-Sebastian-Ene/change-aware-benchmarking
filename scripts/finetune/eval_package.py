"""Pack the fine-tuning evaluations for someone else's analysis, such as fitting IRT models to
the answers (CPU).

    python scripts/finetune/eval_package.py --evals /scratch/$USER/evals \
        --twins /scratch/$USER/evals-twins --report /scratch/$USER/evals/report \
        --mmlu-map mmlu_efficbench_items.csv --out /scratch/$USER/evals/share

Writes two folders into --out, to be zipped and sent together:
- finetune_evals/: a README describing it all, models.csv, questions.csv, excluded.csv, one
  responses_<set>_<format>.npz answer matrix per set and format (laid out like the ablation test
  bed's), eval_report.py's tables in report/, and with --mmlu-map our MMLU question ids against
  efficbench's;
- finetune_evals_results/<model>/: evaluate.py's per-question files as they are, with each
  option's log-likelihood. A retrained twin's folder is its checkpoint's name plus "-twin".
The questions left out are eval_report.py's: those a fine-tuning dataset copies, for every model,
and for the ablation copies the MMLU-Pro questions that picked their units.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from eval_report import FILES, load_models, read_results

TWIN = "-twin"
KINDS = ("base", "checkpoint", "twin", "ablation copy")
SETS = {"mmlu_pro": "MMLU-Pro", "mmlu": "MMLU", "medmcqa": "MedMCQA", "medqa": "MedQA",
        "pubmedqa": "PubMedQA", "gsm8k": "GSM8K"}


def model_table(evals: Path, twins: Path | None) -> pd.DataFrame:
    """Every model scored, in the matrices' order: bases, checkpoints by run and step, twins,
    then the ablation copies."""
    models = load_models(evals)
    models["kind"] = np.where(models.is_base, "base",
                              np.where(models.run == "ablation", "ablation copy", "checkpoint"))
    models["twin_of"] = None
    if twins is not None:
        t = load_models(twins).assign(kind="twin")
        t["twin_of"] = t.model
        t["model"] = t.model + TWIN
        models = pd.concat([models, t.dropna(axis=1, how="all")], ignore_index=True)
    models["order"] = models.kind.map(KINDS.index)
    models = models.sort_values(["order", "run", "step", "model"], na_position="first")
    for col in ("step", "seed"):
        models[col] = pd.to_numeric(models[col]).astype("Int64")
    return models[["model", "kind", "base", "run", "step", "seed", "recipe_id", "twin_of",
                   "dataset", "unit", "selection", "dose"]].reset_index(drop=True)


def exclusions(contamination: Path, targeting: Path, ablated: set):
    """(the left-out questions as a table, eval_report.py's skip(model, set))."""
    tables = sorted(contamination.glob("*.csv"))
    if not tables:
        raise SystemExit(f"no contamination tables in {contamination}")
    copied = pd.concat([pd.read_csv(f, dtype={"question_id": str}).assign(table=f.name)
                        for f in tables], ignore_index=True).drop_duplicates(["set", "question_id"])
    picked = sorted(set(pd.read_csv(targeting).question_id.astype(str))) if ablated else []
    by_set = {s: set(g.question_id) for s, g in copied.groupby("set")}

    def skip(model: str, set_name: str) -> set:
        drop = by_set.get(set_name, set())
        return drop | set(picked) if model in ablated and set_name == "mmlu_pro" else drop

    table = pd.concat([
        pd.DataFrame({"set": copied.set, "question_id": copied.question_id, "models": "all",
                      "why": "a fine-tuning training set copies it (" + copied.table + ")"}),
        pd.DataFrame({"set": "mmlu_pro", "question_id": picked, "models": "ablation copies",
                      "why": "it picked the units the ablation copies zero"}),
    ], ignore_index=True)
    return table, skip


def write_matrices(results: dict, order: list[str], out: Path) -> tuple[pd.DataFrame, list]:
    """One responses_<set>_<format>.npz per result file name, models by questions, -1 where a
    model has no answer; returns (the questions' table, each matrix's shape)."""
    questions, shapes = [], []
    for name in FILES:
        frames = [(m, results[m, name]) for m in order if (m, name) in results]
        if not frames:
            continue
        set_name, fmt = name.split("-")
        ids = pd.unique(np.concatenate([df.question_id.to_numpy() for _, df in frames]))
        where = pd.Series(np.arange(len(ids)), index=ids)
        correct = np.full((len(frames), len(ids)), -1, np.int8)
        pred = np.full_like(correct, -1)
        for i, (_, df) in enumerate(frames):
            cols = where[df.question_id].to_numpy()
            correct[i, cols] = df.correct.astype(np.int8).to_numpy()
            if fmt != "generate":
                pred[i, cols] = df.pred.astype(np.int8).to_numpy()
        arrays = {"correct": correct, "models": np.array([m for m, _ in frames]),
                  "questions": ids.astype(str)}
        if fmt != "generate":
            arrays["pred"] = pred
        np.savez_compressed(out / f"responses_{set_name}_{fmt}.npz", **arrays)
        shapes.append({"set": set_name, "format": fmt, "models": len(frames),
                       "questions": len(ids)})
        first = frames[0][1]
        meta = pd.concat([first] + [df[~df.question_id.isin(first.question_id)]
                                    for _, df in frames[1:]])
        questions.append(pd.DataFrame({
            "set": set_name, "question_id": meta.question_id.to_numpy(),
            "subject": meta.subject.to_numpy(), "topic": meta.topic.to_numpy(),
            "options": (pd.NA if fmt == "generate" else meta.ll.map(len).to_numpy()),
            "answer": (meta.target if fmt == "generate" else meta.answer).to_numpy()}))
    table = pd.concat(questions, ignore_index=True).drop_duplicates(["set", "question_id"])
    return table.reset_index(drop=True), shapes


def copy_results(evals: Path, twins: Path | None, models: pd.DataFrame, dest: Path) -> int:
    """Each model's folder of per-question files, as evaluate.py wrote it."""
    copied = 0
    for m in models.itertuples():
        src = twins / m.twin_of if m.kind == "twin" else evals / m.model
        (dest / m.model).mkdir(parents=True)
        for f in sorted(src.iterdir()):
            if f.is_file() and not f.name.endswith(".partial"):
                shutil.copy2(f, dest / m.model / f.name)
                copied += 1
    return copied


def signed(x) -> str:
    return "-" if pd.isna(x) else f"{100 * x:+.1f}"


def readme(models: pd.DataFrame, shapes: list, excluded: pd.DataFrame, changes: pd.DataFrame,
           mmlu_map: bool) -> str:
    kinds = models.kind.value_counts()
    n_base, n_ckpt = kinds.get("base", 0), kinds.get("checkpoint", 0)
    n_twin, n_copy = kinds.get("twin", 0), kinds.get("ablation copy", 0)
    checkpoints = models[models.kind == "checkpoint"]
    runs = checkpoints.groupby("run", sort=False).agg(
        base=("base", "first"), dataset=("dataset", "first"),
        steps=("step", lambda s: ", ".join(f"{int(v):,}" for v in sorted(s))))
    run_rows = "\n".join(f"| `{run}` | `{r.base}` | {r.dataset} | {r.steps} |"
                         for run, r in runs.iterrows())
    cells = [("medmcqa", "training", "group", "trained specialties"),
             ("medmcqa", "exam", "group", "trained specialties"),
             ("mmlu_pro", "exam", "set", "all"), ("mmlu", "exam", "set", "all"),
             ("gsm8k", "generate", "set", "all")]
    change_rows = []
    for run in runs.index:
        last = checkpoints[checkpoints.run == run].sort_values("step").iloc[-1]
        got = changes[changes.model == last.model].set_index(["set", "format", "level", "name"])
        values = [signed(got.change.get(c)) for c in cells]
        change_rows.append(f"| `{run}` | {int(last.step):,} | " + " | ".join(values) + " |")
    shape_rows = "\n".join(f"| `responses_{s['set']}_{s['format']}.npz` | {s['models']} | "
                           f"{s['questions']:,} |" for s in shapes)
    everyone = excluded[excluded.models == "all"].groupby("set").size()
    parts = [f"{n:,} {SETS.get(s, s)}" for s, n in everyone.sort_values(ascending=False).items()]
    left_out = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    picked = int((excluded.models == "ablation copies").sum())
    pro = next((f"{s['questions']:,}" for s in shapes
                if s["set"] == "mmlu_pro" and s["format"] == "exam"), "all its")
    map_line = ("- `mmlu_efficbench_items.csv`: each MMLU `question_id` here (`subject/k`,\n"
                "  cais/mmlu's order) with efficbench's `item_idx` and `item_id`. **efficbench\n"
                "  numbers questions in the Open LLM Leaderboard's order, not cais/mmlu's**: its\n"
                "  `abstract_algebra_0` is not our `abstract_algebra/0`. Reorder our answers\n"
                "  with this table before using item parameters fitted on efficbench's matrix.\n"
                if mmlu_map else "")
    return f"""# Fine-tuning evaluations

Our own scoring, question by question, of {n_base} base models, {n_ckpt} fine-tuning checkpoints,
{n_twin} retrained twins of checkpoints and {n_copy} ablation copies of Qwen2.5-1.5B, on
MMLU-Pro, MMLU, MedMCQA, MedQA and PubMedQA, and on GSM8K for the maths run. It is for checking
whether a change detector, such as our IRT and MIRT models, sees what fine-tuning changed: the
subject a model was trained on, and what it forgot elsewhere. It goes with the ablation test
bed, whose changes come from damaging models instead.

## Models

| Run | Base model | Trained on | Checkpoints at step |
|---|---|---|---|
{run_rows}

- Every run fine-tunes all of its base model's weights. The health runs train on MedMCQA's
  training questions (every specialty but Dental), each written as "The correct answer is ...";
  the maths run trains on MetaMathQA.
- `qwen2.5-1.5b-health-medmcqa-seed1` repeats the 1.5B health run with seed 1, which changes
  only the order of the training examples; every other run has seed 0.
- Twins (`...-step50-twin`): each health run was first started once to time it, with the full
  run's recipe, seed and settings, on the same node and type of GPU. Its step-50 checkpoint is
  the full run's step 50 trained a second time, so only the GPU's arithmetic differs. A change
  detector should find nothing between a checkpoint and its twin; the second seed shows how far
  two runs of one recipe drift apart.
- Ablation copies: Qwen2.5-1.5B with MLP neurons or attention heads zeroed, health-targeted
  neurons or random units, at the share of units in their name (`d...`). They come from an earlier
  study, not the test bed, and were scored on MMLU-Pro only.

## Formats

- `exam`: the question with lettered options after five worked examples, as on the Open LLM
  Leaderboard: MMLU-Pro uses the leaderboard's prompt word for word, MMLU takes its examples from
  the same subject, MedMCQA and MedQA from their own training or development sets, and PubMedQA
  has none and is answered yes, no or maybe. The answer is the option whose letter the model
  rates most likely. This is the format to compare with leaderboard answer matrices, such as
  efficbench's.
- `training`: the fine-tunes' own format, each option's text after "The correct answer is",
  scored per character with no examples, on the medical questions only: MMLU-Pro health, MMLU's
  nine medical subjects, MedMCQA, MedQA and PubMedQA.
- `generate` (GSM8K only): a worked solution after five worked examples, right when its final
  number is.

## How big the changes are

Change from the base model at each run's last checkpoint, in points; MedMCQA counts only the
specialties the runs trained on. `report/changes.csv` has every checkpoint, subject and
interval, and `report/repeats.csv` compares each checkpoint with its twin and the other seed.

| Run | Last step | MedMCQA (training) | MedMCQA (exam) | MMLU-Pro (exam) | MMLU (exam) | GSM8K |
|---|---|---|---|---|---|---|
{chr(10).join(change_rows)}

## Files

- `models.csv`: one row per model, in the matrices' order. Columns: `model`, `kind` (`base`,
  `checkpoint`, `twin` or `ablation copy`), `base`, `run`, `step`, `seed`, `recipe_id` (the
  same for runs that differ only in seed), `twin_of` (a twin's checkpoint), `dataset` (what the
  run trained on), and for the ablation copies `unit`, `selection` and `dose`.
- `responses_<set>_<format>.npz`: the answer matrices, models by questions: `correct` (1 if
  right, 0 if wrong, -1 if the model has no answer there) and, except for GSM8K, `pred` (the
  index of the option picked, -1 likewise), both int8, with `models` (names as in `models.csv`)
  and `questions` (ids as in `questions.csv`). This is what an IRT model reads.

| File | Models | Questions |
|---|---|---|
{shape_rows}

- `questions.csv`: each question's `set`, `question_id`, `subject`, `topic` (MMLU-Pro's
  source, MedMCQA's topic), `options` (how many) and `answer` (the right option's index; for
  GSM8K the number).
- `excluded.csv`: the questions left out, for which models, and why. Questions that a
  fine-tuning training set copies are left out for every model: {left_out}. The {picked:,}
  MMLU-Pro questions that picked the ablation copies' units are -1 for those copies only.
- `report/`: the tables these numbers come from (`scripts/finetune/eval_report.py`):
  `models.csv`, `accuracy.csv` (by set, subject, topic and group), `changes.csv` (each
  checkpoint or copy against its base model, with a paired 95% interval, McNemar's exact p and
  the Benjamini-Hochberg q within one model, set, format and level), `repeats.csv` (each
  checkpoint against its twin and the same step of the other seed), `letters.csv` (the share of
  answers on each model's most common option) and `checks.csv` (accuracy and GPU per file, and
  for the base models our MMLU-Pro next to the Open LLM Leaderboard's). Accuracies and changes
  there are fractions.
{map_line}- `finetune_evals_results/`, next to this folder: each model's files as scored,
  `<set>-<format>.parquet` with one row per question (the option picked, and `ll`, every
  option's log-likelihood; in the training format also `chars` and `pred_total`, the pick by
  total rather than per character), a `.json` beside each with its accuracy, GPU and timing,
  and `model.json`, where the model came from. GSM8K files hold the reply and the number taken
  from it. They include the left-out questions.

## Good to know

- Every model was scored in bf16 on NVIDIA L4 GPUs, each question computed the same way for a
  model and its base. Computing the same answer another way flips a few percent of answers on
  the small models without moving their accuracy, so changed answers alone are no evidence of
  change; the twins show the same.
- MMLU-Pro here has {pro} questions. The test bed's MMLU-Pro set is smaller, because it leaves
  out the questions used to pick its targeted neurons.
- Datasets, at pinned revisions: TIGER-Lab/MMLU-Pro, cais/mmlu, openlifescienceai/medmcqa,
  GBaker/MedQA-USMLE-4-options-hf, qiaojin/PubMedQA and openai/gsm8k.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--twins", type=Path, help="evaluations of retrained twins (eval_report.py)")
    p.add_argument("--report", type=Path, required=True, help="eval_report.py's --out")
    p.add_argument("--contamination", type=Path,
                   help="contamination.py's tables (default <evals>/contamination)")
    p.add_argument("--targeting", type=Path,
                   default=Path("configs/ablation/mmlu_pro_targeting.csv"),
                   help="MMLU-Pro questions that picked the ablated units: left out for them")
    p.add_argument("--mmlu-map", type=Path, help="efficbench_map.py's table, to include")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    models = model_table(a.evals, a.twins)
    ablated = set(models.model[models.kind == "ablation copy"])
    excluded, skip = exclusions(a.contamination or a.evals / "contamination", a.targeting,
                                ablated)
    results = read_results(a.evals, models.model[models.kind != "twin"], skip)
    twins = models[models.kind == "twin"]
    if len(twins):
        rename = dict(zip(twins.twin_of, twins.model, strict=True))
        results |= {(rename[m], name): df
                    for (m, name), df in read_results(a.twins, twins.twin_of, skip).items()}
    package, raw = a.out / "finetune_evals", a.out / "finetune_evals_results"
    for d in (package, raw):
        if d.exists():
            raise SystemExit(f"{d} exists already: give another --out")
    (package / "report").mkdir(parents=True)
    questions, shapes = write_matrices(results, list(models.model), package)
    models.to_csv(package / "models.csv", index=False)
    questions.to_csv(package / "questions.csv", index=False)
    excluded.to_csv(package / "excluded.csv", index=False)
    for f in sorted(a.report.glob("*.csv")):
        shutil.copy2(f, package / "report" / f.name)
    if a.mmlu_map:
        shutil.copy2(a.mmlu_map, package / "mmlu_efficbench_items.csv")
    changes = pd.read_csv(a.report / "changes.csv", dtype={"name": str})
    (package / "README.md").write_text(readme(models, shapes, excluded, changes,
                                              a.mmlu_map is not None), encoding="utf-8")
    files = copy_results(a.evals, a.twins, models, raw)
    print(f"{len(models)} models, {len(shapes)} answer matrices, {len(questions):,} questions, "
          f"{len(excluded):,} left out; {files} result files copied", flush=True)


if __name__ == "__main__":
    main()
