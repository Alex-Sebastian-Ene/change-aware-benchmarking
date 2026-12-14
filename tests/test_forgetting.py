import numpy as np
import pytest

from cabench.forgetting import (
    Factors,
    additive,
    average_precision,
    f1_top,
    forecast,
    rank_k,
    variance_explained,
)


def planted(rows=60, questions=600, rank=2, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    clean = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, questions))
    return clean, clean + noise * rng.normal(size=clean.shape)


def test_additive_recovers_row_and_column_effects_with_missing_entries():
    rng = np.random.default_rng(1)
    F = 0.3 + rng.normal(size=(30, 1)) + rng.normal(size=(1, 50))
    seen = rng.random(F.shape) > 0.2
    assert np.allclose(additive(F, seen), F, atol=1e-6)
    assert np.allclose(additive(F), F)


def test_rank_k_fills_missing_entries_of_a_low_rank_matrix():
    clean, _ = planted(noise=0)
    seen = np.random.default_rng(2).random(clean.shape) > 0.1
    fit = rank_k(clean, 2, seen, iters=500, tol=1e-8)
    assert np.abs(fit - clean)[~seen].max() < 1e-3


def test_variance_explained_finds_the_planted_rank():
    _, F = planted()
    table = variance_explained(F, ranks=(1, 2, 3), rng=3).set_index("model")
    assert table.loc["rank 2", "r2_heldout"] > 0.99
    assert table.loc["rank 1", "r2_heldout"] < table.loc["rank 2", "r2_heldout"] - 0.1
    assert table.loc["rank 3", "r2_fit"] >= table.loc["rank 2", "r2_fit"]
    assert (table.r2_heldout_shuffled < 0.05).all()
    # Fitting noise alone explains some variance in sample, more with each factor.
    assert table.r2_fit_shuffled.is_monotonic_increasing
    ranked_fits = table.loc[["rank 2", "rank 3"]]
    assert (ranked_fits.r2_fit_shuffled < ranked_fits.r2_fit - 0.5).all()


def two_kinds(rows=60, questions=1500, seed=0):
    """Half the models forget the first third of the questions, half the second third."""
    rng = np.random.default_rng(seed)
    kind = np.arange(rows) % 2
    p = np.full((rows, questions), 0.01)
    third = questions // 3
    p[kind == 0, :third] = 0.4
    p[kind == 1, third:2 * third] = 0.4
    return (rng.random(p.shape) < p).astype(float), np.arange(rows) // 3


def test_forecast_uses_the_seeds_to_tell_the_kinds_apart():
    flips, groups = two_kinds()
    res = forecast(flips, flips, groups, seed_sizes=(30, 100), draws=2, rng=4)
    assert res.row.nunique() == 60 and res.method.nunique() == 4
    ap = res.groupby(["seeds", "method"]).average_precision.mean()
    f1 = res.groupby(["seeds", "method"]).f1.mean()
    rate = flips.mean()
    for s in (30, 100):
        assert ap[s, "random"] == pytest.approx(rate, abs=0.03)
        assert ap[s, "fragility"] > ap[s, "random"] + 0.03  # two thirds over the last
        assert ap[s, "low_rank"] > ap[s, "fragility"] + 0.1
        assert ap[s, "similar"] > ap[s, "fragility"] + 0.1
        assert f1[s, "low_rank"] > f1[s, "fragility"]
    assert ap[100, "low_rank"] >= ap[30, "low_rank"] - 0.02


def test_without_seeds_both_forecasters_are_the_fragility():
    flips, _ = two_kinds(rows=10, questions=90)
    factors = Factors(flips, rank=3)
    empty = np.array([], dtype=int)
    assert np.allclose(factors.low_rank(empty, flips[0, empty]), flips.mean(0))
    assert np.allclose(factors.similar(empty, flips[0, empty]), flips.mean(0))


def test_forecast_can_train_on_one_set_of_models_and_test_on_another():
    flips, _ = two_kinds()
    res = forecast(flips[:50], flips[:50], test=(flips[50:], flips[50:]), seed_sizes=(30,),
                   draws=1, rng=5, methods=("fragility", "low_rank"))
    assert sorted(res.row.unique()) == list(range(10))
    ap = res.groupby("method").average_precision.mean()
    assert ap["low_rank"] > ap["fragility"]


def test_margin_drops_less_the_base_margin_forecast_flips():
    # Every model's margin drops by the same amount per question; a question flips when
    # that drop exceeds the base's margin. Knowing the drops and the margins ranks exactly.
    rng = np.random.default_rng(7)
    drop, margin = rng.exponential(1.0, 400), rng.exponential(1.0, 400)
    F = np.tile(drop, (12, 1)) + 0.01 * rng.normal(size=(12, 400))
    flips = F > margin
    kw = {"seed_sizes": (10,), "draws": 1, "rng": 8, "methods": ("fragility",)}
    less_margin = forecast(F - margin, flips, **kw).average_precision.mean()
    drops_only = forecast(F, flips, **kw).average_precision.mean()
    assert less_margin > 0.98 and drops_only < less_margin - 0.1


def test_ranking_metrics():
    y = np.array([1, 0, 1, 0, 0])
    assert average_precision(np.array([0, 2, 1, 3, 4]), y) == pytest.approx(1)
    assert average_precision(np.array([1, 0, 3, 2, 4]), y) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert f1_top(np.array([0, 1, 2, 3, 4]), y, 2) == pytest.approx(2 * 1 / (2 + 2))
    assert np.isnan(average_precision(np.arange(3), np.zeros(3)))
    assert np.isnan(f1_top(np.arange(3), np.zeros(3), 1))


def test_forgetting_script_builds_every_kind_of_family(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    flips, _ = two_kinds(rows=12, questions=300)
    # Public: a parent right on every question and 12 children, two of them copies.
    eff = tmp_path / "eff"
    eff.mkdir()
    kids = [f"org{i % 4}/kid{i}" for i in range(12)]
    Y = np.vstack([1 - flips, np.ones(300), 1 - flips[:2]]).astype(np.int8)
    np.save(eff / "responses.npy", Y)
    pd.DataFrame({"model_id": [*kids, "base/parent", "copy/a", "copy/b"]}).to_csv(
        eff / "models.csv", index=False)
    lineage = tmp_path / "lineage.csv"
    pd.DataFrame({"child": [*kids, "copy/a", "copy/b", "x/y"],
                  "parent": ["base/parent"] * 14 + ["base/parent"],
                  "evidence": "test", "use": ["fine-tuned"] * 14 + ["related"]}).to_csv(
        lineage, index=False)

    def answers(names, flip_rows, base_wrong=()):
        rows = []
        for name, f in zip(names, flip_rows, strict=True):
            for q in range(300):
                right = q not in base_wrong and not f[q]
                p = 0.9 if right else 0.1
                rows.append({"model": name, "set": "mmlu", "format": "exam",
                             "question_id": str(q), "correct": right, "p_answer": p,
                             "p_max": 0.9, "margin": 0.8})
        return pd.DataFrame(rows)

    testbed = answers(["m-base", *[f"m-abl-s{i // 3}-{i % 3 + 1}" for i in range(12)]],
                      [np.zeros(300, bool), *flips.astype(bool)])
    testbed.to_parquet(tmp_path / "testbed.parquet")
    ours = answers(["m-base", "m-ft-step50", "m-ft-step100", "m-ft2-step50", "m-abl-x"],
                   [np.zeros(300, bool), *flips[:4].astype(bool)], base_wrong={0, 1})
    ours.to_parquet(tmp_path / "ours.parquet")
    excluded = tmp_path / "excluded.csv"
    pd.DataFrame({"set": ["mmlu"], "question_id": ["5"], "reason": "test"}).to_csv(
        excluded, index=False)

    path = Path(__file__).parents[1] / "scripts" / "finetune" / "forgetting_structure.py"
    spec = importlib.util.spec_from_file_location("forgetting_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "forgetting_structure.py", "--out", str(out), "--efficbench", str(eff),
        "--lineage", str(lineage), "--testbed", str(tmp_path / "testbed.parquet"),
        "--excluded", str(excluded), "--ours", str(tmp_path / "ours.parquet"),
        "--min-models", "2", "--seeds", "10", "--draws", "1", "--ranks", "1,2"])
    script.main()
    fam = pd.read_csv(out / "families.csv").set_index("source")
    assert fam.loc["public", "models"] == 12  # the two copies of kid0 and kid1 dropped
    assert fam.loc["public", "groups"] == 4
    assert fam.loc["testbed", "models"] == 12 and fam.loc["testbed", "groups"] == 4
    assert fam.loc["testbed", "questions"] == 299  # question 5 excluded
    assert fam.loc["ours", "models"] == 3  # the ablated copy is not a checkpoint
    assert fam.loc["ours", "groups"] == 2
    assert fam.loc["ours from testbed", "questions"] == 297  # and 0, 1 wrong for our base
    assert fam.loc["ours from testbed", "train_models"] == 12
    low = pd.read_csv(out / "low_rank.csv")
    assert set(low.signal) == {"flip", "logp", "margin"}
    assert set(low.model) == {"additive", "rank 1", "rank 2"}
    sets = script.load_answers(tmp_path / "ours.parquet")
    names, _, correct, logp, logodds = sets["mmlu"]
    assert np.allclose(logodds[correct == 1], np.log(9))  # 0.9 against a runner-up of 0.1
    assert np.allclose(logodds[correct == 0], np.log(1 / 9))  # 0.1 against the pick's 0.9
    assert np.allclose(logp[correct == 1], np.log(0.9))
    res = pd.read_csv(out / "forecast.csv")
    assert set(res.source) == set(fam.index)
    methods = res.groupby("source").method.unique().map(set)
    assert methods["public"] == {"random", "fragility", "low_rank", "similar"}
    assert methods["testbed"] == methods["public"] | {"base_confidence"}
    assert methods["ours from testbed"] == methods["testbed"]
    assert {"r2_fit_shuffled", "r2_heldout_shuffled"} <= set(low.columns)
