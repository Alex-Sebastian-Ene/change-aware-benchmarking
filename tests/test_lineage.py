import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyarrow")  # the matrix scripts need the matrix group
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/matrix"))

import build_tables  # noqa: E402
from utils.lineage import find_row, read_store, to_models  # noqa: E402

BASE, BASE_SHA = "Qwen/Qwen2.5-0.5B", "b" * 40
FT = [
    "variant",
    "model_repo",
    "model_id",
    "path",
    "parent_repo",
    "parent_id",
    "base_repo",
    "base_sha",
    "step",
]
ABL = ["variant", "model_repo", "model_id", "path", "base_repo", "base_sha", "dose"]


def write_lineage(folder: Path, columns: list[str], rows: list[dict]) -> Path:
    """A lineage.csv in `folder`, with each model at <folder>/<variant>/model."""
    folder.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r.setdefault("path", str(folder / r["variant"] / "model"))
    path = folder / "lineage.csv"
    pd.DataFrame(rows).reindex(columns=columns).to_csv(path, index=False)
    return path


def ft_rows():
    return [
        {
            "variant": "s50",
            "model_repo": "finetune/run-s50",
            "model_id": "1" * 40,
            "parent_repo": BASE,
            "parent_id": BASE_SHA,
            "base_repo": BASE,
            "base_sha": BASE_SHA,
            "step": 50,
        },
        {
            "variant": "s100",
            "model_repo": "finetune/run-s100",
            "model_id": "2" * 40,
            "parent_repo": "finetune/run-s50",
            "parent_id": "1" * 40,
            "base_repo": BASE,
            "base_sha": BASE_SHA,
            "step": 100,
        },
    ]


def abl_rows():
    return [
        {
            "variant": "head-d0.2",
            "model_repo": "ablation/head-d0.2",
            "model_id": "3" * 40,
            "base_repo": BASE,
            "base_sha": BASE_SHA,
            "dose": 0.2,
        }
    ]


def test_fine_tuning_parent_and_step_ablation_base_and_no_step(tmp_path):
    ft = pd.read_csv(write_lineage(tmp_path / "ft", FT, ft_rows()), dtype=str)
    abl = pd.read_csv(write_lineage(tmp_path / "abl", ABL, abl_rows()), dtype=str)
    got = to_models(pd.concat([ft, abl], ignore_index=True)).set_index("model_id")
    assert got.loc["finetune/run-s50", "parent_model"] == BASE
    assert got.loc["finetune/run-s100", "parent_model"] == "finetune/run-s50"
    assert got.loc["finetune/run-s100", "checkpoint_step"] == 100
    assert got.loc["ablation/head-d0.2", "parent_model"] == BASE
    assert pd.isna(got.loc["ablation/head-d0.2", "checkpoint_step"])
    assert got.loc["ablation/head-d0.2", "model_revision"] == "3" * 40


def test_conflicting_entries_for_one_model_are_refused(tmp_path):
    a = write_lineage(tmp_path / "a", FT, ft_rows()[:1])
    rows = ft_rows()[:1]
    rows[0]["step"] = 60
    b = write_lineage(tmp_path / "b", FT, rows)
    with pytest.raises(ValueError, match="different lineage entries"):
        read_store(tmp_path / "data", [a, b])


def test_same_row_in_two_tables_is_fine(tmp_path):
    a = write_lineage(tmp_path / "a", FT, ft_rows())
    assert len(read_store(tmp_path / "data", [a, a])) == 2


def test_find_row_looks_above_the_model_folder(tmp_path):
    path = write_lineage(tmp_path / "runs/run", FT, ft_rows())
    src, row = find_row(tmp_path / "runs/run/s100/model", "2" * 40)
    assert src == path and row["step"].tolist() == ["100"]
    assert find_row(tmp_path / "runs/run/s100/model", "9" * 40) is None
    assert find_row(tmp_path / "elsewhere/x/model", "2" * 40) is None
    assert find_row(tmp_path / "runs/run/s100/deeper/model", "2" * 40) is None  # 3 up


def long_rows(models: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"model_id": m, "model_revision": r, "source": s} for m, r, s in models])


def test_build_models_fills_only_models_with_lineage(tmp_path):
    lineage = read_store(tmp_path, [write_lineage(tmp_path / "ft", FT, ft_rows())])
    long = long_rows(
        [
            (BASE, BASE_SHA, "own"),
            ("finetune/run-s100", "2" * 40, "own"),
            ("finetune/run-s100", "8" * 40, "own"),
        ]
    )  # same name, other weights
    built = build_tables.build_models(long, lineage)
    assert list(built.columns) == build_tables.MODELS_SCHEMA.names
    models = built.set_index("model_revision")
    assert models.loc["2" * 40, "parent_model"] == "finetune/run-s50"
    assert models.loc["2" * 40, "checkpoint_step"] == 100
    for rev in (BASE_SHA, "8" * 40):
        assert pd.isna(models.loc[rev, "parent_model"])
        assert pd.isna(models.loc[rev, "checkpoint_step"])


def test_build_models_without_lineage(tmp_path):
    models = build_tables.build_models(long_rows([(BASE, BASE_SHA, "own")]), read_store(tmp_path))
    assert pd.isna(models.loc[0, "checkpoint_step"])


# --- ingest_own.py saves the run's lineage row ---


def own_run(tmp_path: Path, repo: str, sha: str, path: str | None) -> Path:
    """A one-question MMLU-Pro own run of `repo`@`sha`, loaded from `path`."""
    run = tmp_path / f"run-{sha[:4]}"
    (run / "leaderboard_mmlu_pro_pinned").mkdir(parents=True)
    doc = {
        "question_id": 1,
        "question": "Q?",
        "options": ["x", "y"],
        "answer": "A",
        "category": "math",
    }
    sample = {
        "doc_id": 0,
        "doc": doc,
        "target": 0,
        "acc": 1.0,
        "resps": [[["-0.5", True]], [["-1.5", False]]],
    }
    (run / "leaderboard_mmlu_pro_pinned/samples.jsonl").write_text(json.dumps(sample) + "\n")
    manifest = {
        "limit": None,
        "run_id": sha[0] * 64,
        "config_id": "c" * 64,
        "tasks": [{"name": "leaderboard_mmlu_pro_pinned", "benchmark": "leaderboard_mmlu_pro"}],
        "benchmark_versions": {"leaderboard_mmlu_pro_pinned": "0.1"},
        "model": {"repo": repo, "sha": sha, "path": path},
        "harness": {"lm_eval_sha": "h" * 40},
        "runtime": {"utc_time": "2026-12-01T12:00:00+00:00"},
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def ingest(run: Path, data: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/matrix/ingest_own.py"), str(run), "--data", str(data)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_ingest_own_saves_lineage_row_that_build_tables_reads(tmp_path):
    write_lineage(tmp_path / "ft", FT, ft_rows())
    data = tmp_path / "data"
    run = own_run(tmp_path, "finetune/run-s100", "2" * 40, str(tmp_path / "ft/s100/model"))
    assert ingest(run, data).returncode == 0
    saved = pd.read_csv(data / "lineage" / f"{'2' * 40}.csv", dtype=str)
    assert saved["step"].tolist() == ["100"]
    got = read_store(data)
    assert got[["model_id", "parent_model"]].values.tolist() == [
        ["finetune/run-s100", "finetune/run-s50"]
    ]


def test_ingest_own_hub_model_or_no_lineage_saves_nothing(tmp_path):
    data = tmp_path / "data"
    hub = ingest(own_run(tmp_path, BASE, BASE_SHA, None), data)
    lost = ingest(own_run(tmp_path, "finetune/x", "7" * 40, str(tmp_path / "x/model")), data)
    assert hub.returncode == lost.returncode == 0
    assert "no lineage.csv" in lost.stdout
    assert not (data / "lineage").exists()


def test_ingest_own_refuses_a_name_lineage_disagrees_with(tmp_path):
    write_lineage(tmp_path / "ft", FT, ft_rows())
    data = tmp_path / "data"
    run = own_run(tmp_path, "finetune/renamed", "2" * 40, str(tmp_path / "ft/s100/model"))
    result = ingest(run, data)
    assert result.returncode != 0 and "the run calls it 'finetune/renamed'" in result.stderr
    assert not data.exists()  # nothing written


# --- leaderboard metadata for models that also have own runs ---


@pytest.fixture
def leaderboard(monkeypatch):
    """A stand-in for open-llm-leaderboard/contents; records whether it was loaded."""
    import types

    table = pd.DataFrame(
        {
            "fullname": [BASE],
            "Model sha": [BASE_SHA],
            "Architecture": ["Qwen2ForCausalLM"],
            "#Params (B)": [0.49],
            "Base Model": [BASE],
        }
    )
    loads = []

    def load_dataset(name, split):
        loads.append(name)
        return types.SimpleNamespace(to_pandas=lambda: table)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    return loads


@pytest.mark.parametrize("order", [["own", "public"], ["public", "own"]])
def test_model_with_own_and_public_rows_gets_leaderboard_metadata(leaderboard, order):
    long = long_rows([(BASE, BASE_SHA, s) for s in order] + [("ablation/x", "3" * 40, "own")])
    models = build_tables.build_models(long).set_index("model_id")
    assert leaderboard and models.loc[BASE, "family"] == "Qwen2"
    assert models.loc[BASE, "params_b"] == pytest.approx(0.49)
    assert pd.isna(models.loc[BASE, "parent_model"])  # its own base: not a parent
    # on the leaderboard, so public whichever row comes first; the copy is ours only
    assert models["source"].to_dict() == {BASE: "public", "ablation/x": "own"}
    assert models.index.tolist() == [BASE, "ablation/x"]  # first-appearance order kept
    assert pd.isna(models.loc["ablation/x", "family"])


def test_own_only_store_does_not_load_leaderboard(leaderboard):
    build_tables.build_models(long_rows([(BASE, BASE_SHA, "own")]))
    assert leaderboard == []
