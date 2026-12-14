import numpy as np
import pytest

from cabench.confidence import calibration, option_confidence


def test_confidence_renormalises_over_the_options():
    # Probabilities 0.4, 0.3, 0.2 on three options, 0.1 of the mass elsewhere.
    ll = [np.log([0.4, 0.3, 0.2])]
    c = option_confidence(ll, pred=[0], answer=[1]).iloc[0]
    p = np.array([0.4, 0.3, 0.2]) / 0.9
    assert c.n_options == 3
    assert c.p_pred == pytest.approx(p[0]) and c.p_max == pytest.approx(p[0])
    assert c.p_answer == pytest.approx(p[1])
    assert c.margin == pytest.approx(p[0] - p[1])
    assert c.entropy == pytest.approx(-(p * np.log(p)).sum())
    assert c.entropy_norm == pytest.approx(-(p * np.log(p)).sum() / np.log(3))
    assert c.brier == pytest.approx(p[0] ** 2 + (p[1] - 1) ** 2 + p[2] ** 2)
    assert np.exp(c.log_mass) == pytest.approx(0.9)


def test_confidence_handles_mixed_option_counts_and_extremes():
    ll = [[0.0, -1000.0, -1000.0, -1000.0],  # certain, right
          [-50.0] * 10,  # uniform over ten, total log-likelihoods far below zero
          [-3.0, -1.0, -2.0]]  # picked by another rule than the largest p
    c = option_confidence(ll, pred=[0, 4, 0], answer=[0, 9, 1])
    assert c.n_options.tolist() == [4, 10, 3]
    assert c.p_pred[0] == pytest.approx(1) and c.brier[0] == pytest.approx(0)
    assert c.entropy_norm[0] == pytest.approx(0, abs=1e-12) and c.margin[0] == pytest.approx(1)
    assert c.p_pred[1] == pytest.approx(0.1) and c.entropy_norm[1] == pytest.approx(1)
    assert c.margin[1] == pytest.approx(0) and c.log_mass[1] == pytest.approx(-50 + np.log(10))
    assert c.p_pred[2] < c.p_max[2] and c.p_answer[2] == pytest.approx(c.p_max[2])
    assert not c.isna().any().any()


def test_calibration_compares_accuracy_with_confidence_in_bins():
    perfect = calibration([0.25, 0.25, 0.25, 0.25, 0.95], [1, 0, 0, 0, 1])
    assert perfect["accuracy"] == pytest.approx(0.4)
    assert perfect["ece"] == pytest.approx(0.8 * 0 + 0.2 * 0.05)
    sure_and_wrong = calibration([0.9, 0.9], [0, 0])
    assert sure_and_wrong["ece"] == pytest.approx(0.9)
    assert calibration([1.0], [1])["ece"] == pytest.approx(0)  # 1.0 falls in the top bin


def test_confidence_script_reads_both_layouts(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    ours, testbed = tmp_path / "evals" / "m-step50", tmp_path / "testbed" / "v-1"
    ours.mkdir(parents=True)
    testbed.mkdir(parents=True)
    exam = pd.DataFrame({"question_id": [70, 71], "subject": ["law", "law"], "topic": [None] * 2,
                         "answer": [1, 0], "pred": [1, 1], "ll": [[-2.0, -0.5], [-0.1, -3.0]],
                         "correct": [True, False]})
    exam.to_parquet(ours / "mmlu_pro-exam.parquet")
    training = exam.assign(pred_total=[1, 0], chars=[[3, 4]] * 2)
    training.to_parquet(ours / "mmlu_pro-training.parquet")
    generated = pd.DataFrame({"question_id": ["q1"], "reply": ["4"]})
    generated.to_parquet(ours / "gsm8k-generate.parquet")
    exam.drop(columns=["subject", "topic"]).to_parquet(testbed / "mmlu.parquet")

    path = Path(__file__).parents[1] / "scripts" / "finetune" / "confidence.py"
    spec = importlib.util.spec_from_file_location("confidence_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "out"
    for _ in range(2):  # a rerun replaces the table
        monkeypatch.setattr(sys, "argv", ["confidence.py", "--scores", str(tmp_path / "evals"),
                                          "--scores", str(tmp_path / "testbed"), "--out", str(out)])
        script.main()
    rows = pd.read_parquet(out / "answers.parquet")
    keys = zip(rows.model, rows.set, rows.format, strict=True)
    assert sorted(set(keys)) == [
        ("m-step50", "mmlu_pro", "exam"), ("m-step50", "mmlu_pro", "training"),
        ("v-1", "mmlu", "exam")]
    assert len(rows) == 6 and rows.question_id.tolist()[:2] == ["70", "71"]
    assert rows.p_pred.iloc[0] == pytest.approx(1 / (1 + np.exp(-1.5)), rel=1e-6)
    assert rows[rows.model == "v-1"].subject.isna().all()
    summary = pd.read_csv(out / "summary.csv")
    assert summary.questions.tolist() == [2, 2, 2] and summary.accuracy.tolist() == [0.5] * 3
    assert not (out / "answers.parquet.partial").exists()
