import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml


def publish_script():
    path = Path(__file__).parents[1] / "scripts" / "finetune" / "publish_hf.py"
    spec = importlib.util.spec_from_file_location("publish_hf_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def front_matter(card: str) -> dict:
    return yaml.safe_load(card.split("---\n")[1])


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_data_stage_keeps_the_packages_and_card_lists_only_staged_tables(tmp_path):
    publish = publish_script()
    finetune, testbed, forgetting = tmp_path / "ft", tmp_path / "tb", tmp_path / "forgetting"
    pd.DataFrame({"model": ["b", "c1", "c2", "c1-twin", "copy"],
                  "kind": ["base", "checkpoint", "checkpoint", "twin", "ablation copy"],
                  "run": [None, "r", "r", None, "ablation"]}).to_csv(
        write(finetune / "finetune_evals/models.csv"), index=False)
    write(finetune / "finetune_evals/questions.csv", "set,question_id\nmmlu,a/0\n")
    write(finetune / "finetune_evals/report/accuracy.csv", "model,accuracy\nb,0.5\n")
    write(finetune / "finetune_evals_results/b/mmlu-exam.parquet")
    write(finetune / "finetune_evals_results/b/mmlu-exam.parquet.partial")
    record = {"key": "b", "path": "/scratch/someone/hf_cache/b", "repo": "org/b",
              "lineage": "/scratch/someone/runs/lineage.csv",
              "lineage_row": {"path": "/scratch/someone/runs/b/model", "step": 50}}
    write(finetune / "finetune_evals_results/b/model.json", json.dumps(record))
    write(testbed / "ablation_testbed/variants.csv",
          "name,ladder,stage\nbase,,0\nv-1,v,1\nv-2,v,2\n")
    write(testbed / "ablation_testbed/truth.csv", "name,change\nv-1,-0.01\n")
    write(testbed / "ablation_testbed_results/v-1/mmlu.parquet")
    write(forgetting / "forecast.csv", "model,forecast\nc1,0.1\n")
    write(forgetting / "answers.parquet")

    out = tmp_path / "stage"
    folders = {name: root / name for root, names in
               ((finetune, ("finetune_evals", "finetune_evals_results")),
                (testbed, ("ablation_testbed", "ablation_testbed_results"))) for name in names}
    publish.stage(out, folders, {"forgetting": forgetting})
    card = publish.dataset_card(out, "org", None)

    assert (out / "finetune_evals_results/b/mmlu-exam.parquet").exists()
    assert not (out / "finetune_evals_results/b/mmlu-exam.parquet.partial").exists()
    assert (out / "ablation_testbed_results/v-1/mmlu.parquet").exists()
    assert sorted(f.name for f in (out / "forgetting").iterdir()) == ["forecast.csv"]
    staged = json.loads((out / "finetune_evals_results/b/model.json").read_text())
    assert staged == {"key": "b", "repo": "org/b", "lineage_row": {"step": 50}}
    assert json.loads((finetune / "finetune_evals_results/b/model.json").read_text()) == record
    meta = front_matter(card)
    assert meta["license"] == "cc-by-4.0"
    configs = {c["config_name"]: c["data_files"] for c in meta["configs"]}
    assert list(configs) == ["finetune_models", "finetune_questions", "finetune_accuracy",
                             "testbed_variants", "testbed_truth", "forgetting_forecast"]
    assert all((out / f).exists() for f in configs.values())
    assert "2 checkpoints of 1 fine-tuning runs, 1 retrained twins and 1 ablation copies" in card
    assert "2 damaged copies of 1 base models in 1 ladders" in card
    assert "GBaker/MedQA-USMLE-4-options-hf" in card and "huggingface.co/org" in card
    with pytest.raises(SystemExit):
        publish.stage(out, {"finetune_evals": finetune / "finetune_evals"}, {})
    with pytest.raises(SystemExit):
        publish.stage(tmp_path / "other", {"finetune": finetune / "finetune_evals"}, {})


def lineage(method: str, base: str) -> pd.DataFrame:
    return pd.DataFrame({
        "variant": [f"run-step{s}" for s in (50, 150)], "step": [50, 150],
        "examples_seen": [3200, 9600], "val_loss": [2.1, 1.9], "base_repo": base,
        "base_sha": "b" * 40, "dataset": "openlifescienceai/medmcqa", "dataset_sha": "d" * 40,
        "subject": "health", "recipe": "configs/finetune/run.yaml@abc", "method": method})


RUN = {"name": "run", "examples": 9600, "steps_total": 150, "validation_loss": {"0": 2.5},
       "settings": {"batch_size": 64, "max_tokens": 512, "lr": 1e-4, "warmup_steps": 50,
                    "min_lr_ratio": 0.1, "seed": 0, "lora_rank": 16, "lora_alpha": 32,
                    "lora_targets": ["q_proj", "v_proj"]}}


def test_model_card_carries_the_base_licence_and_every_branch():
    publish = publish_script()
    qwen = {"license": "other", "license_name": "qwen",
            "license_link": "https://huggingface.co/Qwen/Qwen2.5-72B/blob/main/LICENSE"}
    card = publish.model_card(RUN, lineage("qlora", "Qwen/Qwen2.5-72B"), qwen, "org/run",
                              "org/evals", None, ships_licence=True)
    meta = front_matter(card)
    assert meta["license_name"] == "qwen" and meta["license_link"] == "LICENSE"
    assert meta["base_model_relation"] == "adapter" and meta["library_name"] == "peft"
    assert "| `step50` | 50 | 3,200 | 2.1000 |" in card and "| `step150` |" in card
    assert 'PeftModel.from_pretrained(base, "org/run", revision="step150")' in card
    assert "Built with Qwen." in card and "huggingface.co/datasets/org/evals" in card

    card = publish.model_card(RUN, lineage("full", "allenai/OLMo-2-1124-7B"),
                              {"license": "apache-2.0"}, "org/run", None, None, True)
    meta = front_matter(card)
    assert meta["license"] == "apache-2.0" and "license_name" not in meta
    assert meta["base_model_relation"] == "finetune" and meta["library_name"] == "transformers"
    assert "Built with Qwen" not in card and "PeftModel" not in card


def test_checkpoint_files_replace_the_base_card_and_add_the_record(tmp_path):
    publish = publish_script()
    for name in ("model/README.md", "model/.gitattributes", "model/config.json",
                 "model/LICENSE", "finetune.json"):
        write(tmp_path / name)
    assert sorted(publish.checkpoint_files(tmp_path)) == ["LICENSE", "config.json",
                                                          "finetune.json"]


def test_only_finished_runs_are_published(tmp_path):
    publish = publish_script()
    for name, last, total in (("done", 150, 150), ("going", 50, 150)):
        pd.DataFrame({"step": [50, last]}).to_csv(write(tmp_path / name / "lineage.csv"))
        (tmp_path / name / "run.json").write_text(json.dumps({"steps_total": total}))
    assert [d.name for d in publish.finished_runs(tmp_path, None)] == ["done"]
    with pytest.raises(SystemExit):
        publish.finished_runs(tmp_path, ["done", "missing"])
