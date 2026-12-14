"""Put the evaluations and the fine-tuned models on the Hugging Face Hub (CPU; uploading needs
the internet, so run it on a login node after `hf auth login`).

    # gather the packages into one folder laid out as the dataset, with its card, to check
    python scripts/finetune/publish_hf.py data --out /scratch/$USER/hf-data \
        --folder finetune_evals=/scratch/$USER/evals/share/finetune_evals \
        --folder finetune_evals_results=/scratch/$USER/evals/share/finetune_evals_results \
        --folder ablation_testbed=/scratch/$USER/testbed/package \
        --folder ablation_testbed_results=/scratch/$USER/testbed/results \
        --extra forgetting=/scratch/$USER/forgetting/full \
        --extra confidence=/scratch/$USER/evals/confidence --models-org ORG
    # then upload that folder as a private dataset repository
    python scripts/finetune/publish_hf.py data --out /scratch/$USER/hf-data --upload ORG/NAME

    # one private model repository per finished run, every checkpoint on a branch named after
    # its step and the last one also on main; without --upload it only prints what it would do
    python scripts/finetune/publish_hf.py models --runs /scratch/$USER/finetune/runs --org ORG \
        --dataset ORG/NAME [--only RUN ...] [--last-only] [--upload]

Each --folder is staged as it is, under the name its package's README gives it, so the READMEs
stay right; files are hard-linked where the filesystem allows, which costs no space or file
quota. --extra stages a folder's CSV tables only.
Repositories are created private: making them public is done on the Hub.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import yaml

from cabench.evaluation import SETS

SOURCE_LICENCES = {"TIGER-Lab/MMLU-Pro": "MIT", "cais/mmlu": "MIT",
                   "openlifescienceai/medmcqa": "Apache-2.0",
                   "GBaker/MedQA-USMLE-4-options-hf": "CC BY-SA 4.0",
                   "qiaojin/PubMedQA": "MIT", "openai/gsm8k": "MIT"}
PARTS = {  # the folders --folder takes, and what each holds
    "finetune_evals": "fine-tuning evaluations: answer matrices, models, questions and report "
                      "tables",
    "finetune_evals_results": "each fine-tuning model's answers as scored, with every option's "
                              "log-likelihood",
    "ablation_testbed": "ablation test bed: answer matrices, variants and each variant's true "
                        "change",
    "ablation_testbed_results": "each test-bed model's answers as scored, with every option's "
                                "log-probability, and the unit orders",
}
CONFIGS = [  # tables shown in the dataset viewer, when staged
    ("finetune_models", "finetune_evals/models.csv"),
    ("finetune_questions", "finetune_evals/questions.csv"),
    ("finetune_accuracy", "finetune_evals/report/accuracy.csv"),
    ("finetune_changes", "finetune_evals/report/changes.csv"),
    ("testbed_variants", "ablation_testbed/variants.csv"),
    ("testbed_truth", "ablation_testbed/truth.csv"),
]
ADAPTERS = ("lora", "qlora")


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage(out: Path, folders: dict[str, Path], extras: dict[str, Path]) -> None:
    """Hard-link (or copy) each folder into out under its name, and each extra folder's CSVs."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: give another --out")
    for name, src in folders.items():
        if name not in PARTS or not src.is_dir():
            raise SystemExit(f"--folder takes {', '.join(PARTS)}, each an existing folder")
        shutil.copytree(src, out / name, copy_function=link_or_copy,
                        ignore=shutil.ignore_patterns("*.partial"))
    for name, src in extras.items():
        tables = sorted(src.glob("*.csv"))
        if not tables:
            raise SystemExit(f"no CSV tables in {src}")
        (out / name).mkdir(parents=True)
        for f in tables:
            link_or_copy(f, out / name / f.name)
    drop_local_paths(out)


def without_paths(record):
    """record without the entries, at any depth, whose value is an absolute file path."""
    if isinstance(record, dict):
        return {k: without_paths(v) for k, v in record.items()
                if not (isinstance(v, str) and v.startswith("/"))}
    if isinstance(record, list):
        return [without_paths(v) for v in record]
    return record


def drop_local_paths(out: Path) -> int:
    """Take the scoring machine's file paths out of the staged JSON records (model.json's
    `path`, `lineage` and the lineage row's `path` name the account's scratch folder); the
    repositories and revisions beside them say where each model came from."""
    dropped = 0
    for f in out.rglob("*.json"):
        record = json.loads(f.read_text())
        kept = without_paths(record)
        if kept != record:
            f.unlink()  # staged files are hard links: write a new file, not the original
            f.write_text(json.dumps(kept, indent=2) + "\n")
            dropped += 1
    return dropped


def folder_size(d: Path) -> tuple[int, int]:
    files = [f for f in d.rglob("*") if f.is_file()]
    return len(files), sum(f.stat().st_size for f in files)


def megabytes(size: int) -> str:
    return f"{size / 1e6:,.{1 if size < 1e7 else 0}f} MB"


def dataset_card(out: Path, models_org: str | None, code: str | None) -> str:
    """The dataset's README: what each folder holds, the viewer's tables, the sources and the
    licences."""
    configs = [(name, path) for name, path in CONFIGS if (out / path).exists()]
    folders = sorted(d for d in out.iterdir() if d.is_dir() and not d.name.startswith("."))
    for d in folders:
        if d.name not in PARTS:
            configs += [(f"{d.name}_{f.stem}", f"{d.name}/{f.name}")
                        for f in sorted(d.glob("*.csv"))]
    meta = {"license": "cc-by-4.0", "language": ["en"],
            "pretty_name": "Language models before and after known changes",
            "tags": ["evaluation", "fine-tuning", "ablation", "item-response-theory"],
            "configs": [{"config_name": n, "data_files": p} for n, p in configs]}
    lines = []
    if (out / "finetune_evals/models.csv").exists():
        models = pd.read_csv(out / "finetune_evals/models.csv")
        kinds = models.kind.value_counts()
        runs = models[models.kind == "checkpoint"].run.nunique()
        lines.append(
            f"- **Fine-tuning** (`finetune_evals/`): {kinds.get('base', 0)} base models, "
            f"{kinds.get('checkpoint', 0)} checkpoints of {runs} fine-tuning runs, "
            f"{kinds.get('twin', 0)} retrained twins and {kinds.get('ablation copy', 0)} "
            "ablation copies, scored on MMLU-Pro, MMLU, MedMCQA, MedQA and PubMedQA (GSM8K too "
            "for the maths run). The change is what each model learned and forgot.")
    if (out / "ablation_testbed/variants.csv").exists():
        variants = pd.read_csv(out / "ablation_testbed/variants.csv")
        damaged = variants[variants.stage > 0]
        lines.append(
            f"- **Ablation test bed** (`ablation_testbed/`): {len(damaged)} damaged copies of "
            f"{(variants.stage == 0).sum()} base models in {damaged.ladder.nunique()} ladders of "
            "growing damage, scored on MMLU-Pro and MMLU, with each copy's true change.")
    for d in folders:
        if d.name not in PARTS:
            names = ", ".join(f"`{f.name}`" for f in sorted(d.glob("*.csv")))
            lines.append(f"- `{d.name}/`: tables computed from these answers ({names}).")
    rows = []
    for d in folders:
        n, size = folder_size(d)
        what = PARTS.get(d.name, f"{d.name} tables")
        rows.append(f"| `{d.name}/` | {what} | {n:,} | {megabytes(size)} |")
    viewer = "\n".join(f"| `{n}` | `{p}` |" for n, p in configs)
    sources = "\n".join(f"| {name} | [{repo}](https://huggingface.co/datasets/{repo}) | "
                        f"`{sha[:12]}` | {SOURCE_LICENCES[repo]} |"
                        for name, (repo, sha) in SETS.items())
    links = []
    if models_org:
        links.append(f"The fine-tuned models, every checkpoint on its own branch, are at "
                     f"[huggingface.co/{models_org}](https://huggingface.co/{models_org}).")
    if code:
        links.append(f"The code that made all of this: <{code}>.")
    nl = "\n"
    return f"""---
{yaml.safe_dump(meta, sort_keys=False).strip()}
---

# Language models before and after known changes

Question-by-question answers of language models before and after a change whose effect is known,
for testing whether a benchmark, or a cheaper test drawn from it, finds a change when there is
one, measures its size, and stays quiet when there is none.

{nl.join(lines)}

Each folder's README describes its files. The `*_results/` folders hold what the packages were
built from: every model's answers with each option's log-likelihood, including the questions a
package leaves out (listed in its `excluded.csv`); drop those before using them with the package.

| Folder | What | Files | Size |
|---|---|---|---|
{nl.join(rows)}

The dataset viewer shows these tables:

| Table | File |
|---|---|
{viewer}

## Questions

The files name each question by its `question_id` and do not copy its text. The questions are
in these datasets, at these revisions:

| Set | Dataset | Revision | Licence |
|---|---|---|---|
{sources}

## Licence

These files are under CC BY 4.0. The questions, and the correct answers recorded with them, stay
under their datasets' licences above.

{(nl + nl).join(links)}
"""


def checkpoint_files(checkpoint: Path) -> dict[str, Path]:
    """A checkpoint's files as they go into the repository: the model folder's files (without
    the base model's card, which the run's card replaces) and the checkpoint's record."""
    model = checkpoint / "model"
    files = {f.relative_to(model).as_posix(): f for f in sorted(model.rglob("*"))
             if f.is_file() and f.name not in ("README.md", ".gitattributes")}
    if (checkpoint / "finetune.json").exists():
        files["finetune.json"] = checkpoint / "finetune.json"
    return files


def model_card(run: dict, lineage: pd.DataFrame, licence: dict, repo: str,
               dataset: str | None, code: str | None, ships_licence: bool) -> str:
    """A run's model card: what was trained, each checkpoint's branch, how to load it and the
    base model's licence."""
    first = lineage.iloc[0]
    adapter = first.method in ADAPTERS
    s = run["settings"]
    meta = {"license": licence.get("license", "other")}
    if meta["license"] == "other":
        meta["license_name"] = licence.get("license_name")
        meta["license_link"] = "LICENSE" if ships_licence else licence.get("license_link")
    meta |= {"base_model": first.base_repo,
             "base_model_relation": "adapter" if adapter else "finetune",
             "library_name": "peft" if adapter else "transformers",
             "datasets": [first.dataset], "language": ["en"], "pipeline_tag": "text-generation"}
    branches = "\n".join(
        f"| `step{int(r.step)}` | {int(r.step):,} | {int(r.examples_seen):,} | {r.val_loss:.4f} |"
        for r in lineage.itertuples())
    last = int(lineage.step.iloc[-1])
    if adapter:
        how = (f"rank-{s['lora_rank']} LoRA adapters (alpha {s['lora_alpha']}) on "
               f"{', '.join(s['lora_targets'])} of every block, trained on the base model frozen "
               "in 4 bits (NF4). This repository holds the adapters; they were scored merged into "
               "the bfloat16 base, as below")
        load = f"""import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("{first.base_repo}", revision="{first.base_sha}",
                                            dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "{repo}", revision="step{last}").merge_and_unload()"""
    else:
        how = "every weight trained"
        load = f"""import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("{repo}", revision="step{last}",
                                             dtype=torch.bfloat16)"""
    sources = [f"- Every checkpoint's answers, and the base model's, question by question: "
               f"[{dataset}](https://huggingface.co/datasets/{dataset})." if dataset else "",
               f"- Code: <{code}>." if code else ""]
    name = meta.get("license_name") or meta["license"]
    licence_line = f"The base model's licence applies: `{name}`"
    licence_line += ", in `LICENSE`." if ships_licence else "."
    if first.base_repo.startswith("Qwen/") and meta["license"] == "other":
        licence_line += "\n\nBuilt with Qwen."
    return f"""---
{yaml.safe_dump(meta, sort_keys=False).strip()}
---

# {run['name']}

[{first.base_repo}](https://huggingface.co/{first.base_repo}) fine-tuned on
[{first.dataset}](https://huggingface.co/datasets/{first.dataset}) ({first.subject}), with
{how}. It was made to test whether benchmarks pick up what fine-tuning changes, what a model
learns and what it forgets, and is not meant for use: it is not a medical tool.

## Checkpoints

Each checkpoint is on a branch named after its step, and `main` holds the last one. Each step
continues from the one before. Validation loss before training: {run['validation_loss']['0']:.4f}.

| Branch | Step | Examples seen | Validation loss |
|---|---|---|---|
{branches}

```python
{load}
```

## Training

- Base model: `{first.base_repo}` at `{first.base_sha}`.
- Data: `{first.dataset}` at `{first.dataset_sha}`, {run['examples']:,} examples.
- {int(run['steps_total']):,} steps of {s['batch_size']} examples, at most {s['max_tokens']} tokens
  each; learning rate {s['lr']:g} after {s['warmup_steps']} warm-up steps, decaying to
  {s['min_lr_ratio']:g} of it; seed {s['seed']}.
- Recipe: `{first.recipe}`; each checkpoint's record is in its `finetune.json`.
{chr(10).join(n for n in sources if n)}

## Licence

{licence_line}
"""


def finished_runs(runs: Path, only: list[str] | None) -> list[Path]:
    found = []
    for d in sorted(p for p in runs.iterdir() if (p / "lineage.csv").exists()):
        if only and d.name not in only:
            continue
        run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else None
        last = pd.read_csv(d / "lineage.csv").step.max()
        if run is None or last != run["steps_total"]:
            print(f"{d.name}: not finished, skipped")
            continue
        found.append(d)
    missing = set(only or []) - {d.name for d in runs.iterdir()}
    if missing:
        raise SystemExit(f"no such runs: {sorted(missing)}")
    return found


def publish_models(a) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    for run_dir in finished_runs(a.runs, a.only):
        run = json.loads((run_dir / "run.json").read_text())
        lineage = pd.read_csv(run_dir / "lineage.csv").sort_values("step")
        first = lineage.iloc[0]
        info = api.model_info(first.base_repo, revision=first.base_sha)
        licence = info.card_data.to_dict() if info.card_data else {}
        base_has_licence = any(f.rfilename == "LICENSE" for f in info.siblings or [])
        repo = f"{a.org}/{run_dir.name}"
        rows = lineage.iloc[-1:] if a.last_only else lineage
        plan = {f"step{int(r.step)}": checkpoint_files(run_dir / r.variant)
                for r in rows.itertuples()}
        ships = base_has_licence or all("LICENSE" in f for f in plan.values())
        card = model_card(run, lineage, licence, repo, a.dataset, a.code, ships)
        size = sum(p.stat().st_size for f in plan.values() for p in f.values())
        print(f"{repo}: branches {', '.join(plan)} and main, {size / 1e9:.1f} GB, "
              f"licence {licence.get('license_name') or licence.get('license')}")
        if not a.upload:
            print(card)
            continue
        api.create_repo(repo, private=True, exist_ok=True)
        start = api.list_repo_commits(repo)[-1].commit_id  # the repository's first commit
        extra = {"README.md": card.encode()}
        for branch, files in plan.items():
            if "LICENSE" not in files and base_has_licence:
                files["LICENSE"] = Path(hf_hub_download(first.base_repo, "LICENSE",
                                                        revision=first.base_sha))
            ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v))
                   for k, v in files.items()]
            ops += [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in extra.items()]
            targets = [branch] + (["main"] if branch == f"step{int(lineage.step.iloc[-1])}" else [])
            for target in targets:
                if target != "main":
                    api.create_branch(repo, branch=target, revision=start, exist_ok=True)
                api.create_commit(repo, operations=ops, revision=target,
                                  commit_message=f"{run_dir.name} at {branch}")
                print(f"  {repo}@{target} done")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="what", required=True)
    d = sub.add_parser("data", help="stage the dataset folder, and upload it with --upload")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--folder", action="append", default=[], metavar="NAME=DIR",
                   help=f"stage DIR as NAME/, one of {', '.join(PARTS)}")
    d.add_argument("--extra", action="append", default=[], metavar="NAME=DIR",
                   help="stage DIR's CSV tables as NAME/")
    d.add_argument("--models-org", help="where the model repositories are, for the card")
    d.add_argument("--code", help="the code's URL, for the card")
    d.add_argument("--upload", metavar="ORG/NAME", help="upload --out to this dataset repository")
    m = sub.add_parser("models", help="one model repository per finished run")
    m.add_argument("--runs", type=Path, required=True)
    m.add_argument("--org", required=True)
    m.add_argument("--dataset", help="the evaluations' dataset repository, for the cards")
    m.add_argument("--code", help="the code's URL, for the cards")
    m.add_argument("--only", nargs="+", help="these runs only")
    m.add_argument("--last-only", action="store_true", help="only each run's last checkpoint")
    m.add_argument("--upload", action="store_true", help="without it, only print the plan")
    a = p.parse_args()
    if a.what == "models":
        return publish_models(a)
    folders, extras = ({k: Path(v) for k, v in (e.split("=", 1) for e in given)}
                       for given in (a.folder, a.extra))
    if folders or extras:
        stage(a.out, folders, extras)
        (a.out / "README.md").write_text(dataset_card(a.out, a.models_org, a.code),
                                         encoding="utf-8")
        for f in sorted(a.out.iterdir()):
            if f.is_dir():
                n, size = folder_size(f)
                print(f"{f.name}/: {n:,} files, {megabytes(size)}")
        print(f"staged in {a.out}; read {a.out / 'README.md'} before uploading")
    if a.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(a.upload, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(repo_id=a.upload, repo_type="dataset", folder_path=a.out,
                                private=True)
        print(f"uploaded to https://huggingface.co/datasets/{a.upload} (private)")


if __name__ == "__main__":
    main()
