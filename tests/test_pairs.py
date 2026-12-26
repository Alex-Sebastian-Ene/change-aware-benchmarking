import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cabench import pairs as pairs_module
from cabench.pairs import (
    change_interval,
    change_target,
    corrected_change,
    drop_near_duplicates,
    find_pairs,
    heldout_losses,
    learn_prior,
    model_change,
    pair_problem,
    paired_change,
    parent_context,
    parent_design,
    power_allocation,
    predict_child,
)


def simulate_family(rng, n_pairs=40, n_items=1500, n_subjects=5):
    """Parents follow 1-D IRT plus item quirks; children keep most answers and gain in a subject.

    The subject gain and the quirks are outside plain IRT, so the model is misspecified.
    """
    alpha, beta = rng.normal(1, 0.3, (n_items, 1)), rng.normal(size=n_items)
    codes = np.arange(n_items) % n_subjects
    theta = rng.normal(size=(n_pairs, 1))
    P = expit(theta @ alpha.T - beta + rng.normal(0, 1, (n_pairs, n_items)))
    parents = (rng.random(P.shape) < P).astype(float)
    children = parents.copy()
    for m, y in enumerate(children):
        target = codes == m % n_subjects
        gain = (y == 0) & target & (rng.random(n_items) < 0.4)
        forget = (y == 1) & (rng.random(n_items) < 0.03)
        y[gain], y[forget] = 1, 0
    train_theta = rng.normal(size=(100, 1))
    problems = [
        pair_problem(p, c, alpha, beta, train_theta, codes, n_subjects)
        for p, c in zip(parents, children, strict=True)
    ]
    return problems


def test_find_pairs_follows_lineage_and_needs_the_parent_in_the_matrix():
    models = pd.DataFrame(
        {
            "model_id": ["base", "child", "grandchild", "orphan"],
            "parent_model": [None, "base", "child", "missing"],
        }
    )
    rows = ["base@1", "child@2", "grandchild@3", "orphan@4"]
    pairs, roots = find_pairs(models, rows)
    assert pairs.child.tolist() == ["child@2", "grandchild@3"]
    assert pairs.parent.tolist() == ["base@1", "child@2"]
    assert pairs.root.tolist() == ["base", "base"]
    assert roots.tolist() == ["base", "base", "base", "missing"]


def test_near_duplicate_siblings_are_dropped_and_missing_answers_ignored():
    rng = np.random.default_rng(0)
    a, other = rng.integers(0, 2, (2, 500)).astype(float)
    clone = a.copy()
    clone[:50] = np.nan
    Y = np.array([a, clone, other])
    pairs = pd.DataFrame({"child": ["a", "clone", "other"], "parent": "p", "root": "p"})
    kept = drop_near_duplicates(pairs, Y, ["a", "clone", "other"])
    assert kept.child.tolist() == ["a", "other"]


def test_interval_has_width_when_no_answer_flipped():
    row = change_interval(0.0, np.zeros(50), 1000)
    assert row["low_95"] < 0 < row["high_95"]
    assert row["high_95"] - row["low_95"] > row["high_80"] - row["low_80"]


def test_corrected_change_is_unbiased_and_beats_paired_when_the_model_is_wrong():
    rng = np.random.default_rng(0)
    problems = simulate_family(rng)
    train, test = problems[:20], problems[20:]
    prior = learn_prior(train)
    k, paired, corrected, covered = 200, [], [], []
    for problem in test:
        n_items, truth = len(problem["X"]), problem["true_change"]
        for _ in range(10):
            items = rng.permutation(n_items)[:k]
            paired.append(paired_change(problem, items)[0] - truth)
            estimate, residuals = corrected_change(problem, items, prior)
            corrected.append(estimate - truth)
            row = change_interval(estimate, residuals, n_items)
            covered.append(row["low_95"] <= truth <= row["high_95"])
    corrected, paired = np.array(corrected), np.array(paired)
    assert abs(corrected.mean()) < 0.003
    assert np.abs(corrected).mean() < np.abs(paired).mean()
    assert 0.9 <= np.mean(covered) <= 0.99


def test_parent_terms_improve_heldout_prediction_and_model_uses_seen_answers():
    problems = simulate_family(np.random.default_rng(1), n_pairs=12)
    prior = learn_prior(problems[:8])
    losses = pd.DataFrame([heldout_losses(p, prior) for p in problems[8:]]).mean()
    assert losses["+ parent answers"] < losses["ability shift"]
    assert losses["+ subject drift"] < losses["+ parent answers"]

    problem = problems[8]
    everything = np.arange(len(problem["X"]))
    assert model_change(problem, everything, prior) == pytest.approx(problem["true_change"])


def test_run_pairs_end_to_end(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    import run_pairs

    rng = np.random.default_rng(2)
    n_items, n_roots = 300, 12
    alpha, beta = rng.normal(1, 0.3, (n_items, 1)), rng.normal(size=n_items)
    theta = rng.normal(size=(n_roots, 1))
    parents = (rng.random((n_roots, n_items)) < expit(theta @ alpha.T - beta)).astype(np.float32)
    children = parents.copy()
    flips = rng.random(children.shape) < 0.08
    children[flips] = 1 - children[flips]
    Y = np.vstack([parents, children])
    Y[0, :5] = np.nan
    parent_rows = [f"p{i}@a" for i in range(n_roots)]
    child_rows = [f"c{i}@b" for i in range(n_roots)]
    pairs = pd.DataFrame(
        {
            "child": child_rows,
            "parent": parent_rows,
            "root": [f"p{i}" for i in range(n_roots)],
            "kind": run_pairs.FOCUS,
        }
    )
    roots = np.tile(pairs["root"].to_numpy(), 2)
    summary, paired, checks = run_pairs.run(
        Y,
        np.array(parent_rows + child_rows),
        pairs,
        roots,
        np.arange(n_items) % 3,
        tmp_path,
        n_dims=1,
        ks=[20, 100],
        seeds=range(2),
        folds=run_pairs.make_folds(pairs, n_folds=3),
        epochs=50,
    )
    assert set(summary.method) == {
        run_pairs.PAIRED,
        run_pairs.GAP,
        run_pairs.VOPTIMAL,
        run_pairs.MODEL,
        run_pairs.CORRECTED,
    }
    assert summary.abs_error.notna().all() and len(checks) == 8
    assert (tmp_path / "predictions.csv").exists() and len(paired) == 10
    assert summary.loc[summary.method == run_pairs.VOPTIMAL, "coverage_95"].notna().all()


def test_conformal_intervals_cover_at_the_stated_rate():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from run_pairs import VOPTIMAL, conformal_intervals

    rng = np.random.default_rng(4)
    n_pairs = 400
    truth = rng.normal(0, 0.02, n_pairs)
    records = pd.DataFrame(
        {
            "method": VOPTIMAL,
            "k": 100,
            "split": np.arange(n_pairs) % 5,
            "model_id": np.arange(n_pairs),
            "true_score": truth,
            "pred_score": truth + rng.standard_t(3, n_pairs) * 0.01,
        }
    )
    records["abs_error"] = (records.pred_score - records.true_score).abs()
    records = conformal_intervals(records)
    for level in (80, 95):
        covered = records.true_score.between(records[f"low_{level}"], records[f"high_{level}"])
        assert abs(covered.mean() - level / 100) < 0.04


def _seed_records(errors_by_k, method):
    """One row per k, model and seed; errors_by_k[k][m, s] is model m's absolute error at seed s."""
    frames = []
    for k, errors in errors_by_k.items():
        n_models, n_seeds = errors.shape
        model = np.repeat(np.arange(n_models), n_seeds)
        frames.append(
            pd.DataFrame(
                {
                    "method": method,
                    "k": k,
                    "split": model % 5,
                    "model_id": model,
                    "seed": np.tile(np.arange(n_seeds), n_models),
                    "pred_score": np.linspace(-0.05, 0.05, len(model)),
                    "abs_error": errors.ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _intervals_from_pool(records, pool_of):
    """Split conformal with the calibration scores pool_of(other folds' rows at this k)."""
    out = records.copy()
    for (k, split), rows in records.groupby(["k", "split"]):
        pool = np.sort(np.asarray(pool_of(records[(records.k == k) & (records.split != split)])))
        for level in (80, 95):
            rank = int(np.ceil((len(pool) + 1) * level / 100))
            half_width = pool[rank - 1] if rank <= len(pool) else np.inf
            out.loc[rows.index, f"low_{level}"] = rows.pred_score - half_width
            out.loc[rows.index, f"high_{level}"] = rows.pred_score + half_width
    return out


def _per_model_mean(rows):
    """The `_zhang/` pool: one mean per model over its seeds."""
    return rows.groupby(["k", "split", "model_id"]).abs_error.mean()


def _every_row(rows):
    return rows.abs_error


def _ends(records):
    return records[["low_80", "high_80", "low_95", "high_95"]].to_numpy()


def _all_equal(errors):
    return (errors == errors[0]).all()


def _model_weighted_half_width(rows, level, collapse):
    """Reference rule in exact fractions: each model weighs 1, spread over its non-missing errors
    (one score, their mean, when collapse(errors)); the test point weighs 1."""
    scores = []
    for _, g in rows.groupby(["k", "split", "model_id"]):
        errors = g.abs_error.dropna().to_numpy()
        if len(errors) == 0:
            continue
        if collapse(errors):
            scores.append((g.abs_error.mean(), Fraction(1)))
        else:
            scores.extend((e, Fraction(1, len(errors))) for e in errors)
    need = Fraction(level, 100) * (sum(w for _, w in scores) + 1)
    total = Fraction(0)
    for score, weight in sorted(scores):
        total += weight
        if total >= need:
            return score
    return np.inf


def _intervals_by_rule(records, collapse=_all_equal):
    out = records.copy()
    for (k, split), rows in records.groupby(["k", "split"]):
        other = records[(records.k == k) & (records.split != split)]
        for level in (80, 95):
            half_width = _model_weighted_half_width(other, level, collapse)
            out.loc[rows.index, f"low_{level}"] = rows.pred_score - half_width
            out.loc[rows.index, f"high_{level}"] = rows.pred_score + half_width
    return out


def _dyadic(rng, n_models, n_values):
    """Different dyadic errors within each model: sums are exact, so a mean of equal values is the
    value itself."""
    draws = [rng.choice(np.arange(1, 400), n_values, replace=False) for _ in range(n_models)]
    return np.stack(draws) / 4096


def test_conformal_intervals_keep_the_per_model_mean_for_seed_constant_errors():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from run_pairs import VOPTIMAL, conformal_intervals

    rng = np.random.default_rng(5)
    errors = {k: np.repeat(rng.gamma(2, 0.01, (60, 1)), 20, axis=1) for k in (50, 100)}
    records = _seed_records(errors, VOPTIMAL)
    new = conformal_intervals(records.copy())
    np.testing.assert_array_equal(_ends(new), _ends(_intervals_from_pool(records, _per_model_mean)))


def test_conformal_intervals_weight_each_model_once_when_errors_vary_by_seed():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from run_pairs import conformal_intervals

    rng = np.random.default_rng(6)
    errors = {k: rng.gamma(2, 0.01, (60, 20)) for k in (50, 100)}
    records = _seed_records(errors, "random + ridge (Zhang)")
    new = conformal_intervals(records.copy(), method="random + ridge (Zhang)")
    np.testing.assert_array_equal(_ends(new), _ends(_intervals_by_rule(records)))
    width = new.high_95 - new.low_95
    # seed means are tighter than single draws, so the per-model-mean pool is narrower
    old = _intervals_from_pool(records, _per_model_mean)
    assert (width > old.high_95 - old.low_95).all()
    # the test point counts as a whole model, not one row: at least as wide as the per-row pool
    per_row = _intervals_from_pool(records, _every_row)
    assert (width >= per_row.high_95 - per_row.low_95).all()
    assert (width > per_row.high_95 - per_row.low_95).any()


def test_conformal_intervals_mixed_pool_weighs_models_equally():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from run_pairs import VOPTIMAL, conformal_intervals

    rng = np.random.default_rng(7)
    errors = {}
    for k in (50, 100):
        constant = np.repeat(_dyadic(rng, 40, 1), 4, axis=1)
        varying = _dyadic(rng, 40, 4)
        tied = np.repeat(_dyadic(rng, 10, 2), 2, axis=1)  # seeds [a, a, b, b]: ties, not all equal
        errors[k] = rng.permutation(np.concatenate([constant, varying, tied]))
    records = _seed_records(errors, VOPTIMAL)
    other = records.assign(method="random + paired", low_80=-1.0, high_80=1.0)
    new = conformal_intervals(pd.concat([records, other], ignore_index=True))

    mine = new[new.method == VOPTIMAL].reset_index(drop=True)
    np.testing.assert_array_equal(_ends(mine), _ends(_intervals_by_rule(records)))
    alternatives = [
        _intervals_from_pool(records, _every_row),  # unweighted: a varying model counts 4 times
        _intervals_from_pool(records, _per_model_mean),
        _intervals_by_rule(records, collapse=lambda e: len(set(e)) < len(e)),  # ties merged
    ]
    for alternative in alternatives:
        assert not np.array_equal(_ends(mine), _ends(alternative))
    untouched = new[new.method == "random + paired"]
    assert (untouched.low_80 == -1.0).all() and (untouched.high_80 == 1.0).all()
    assert untouched.low_95.isna().all()


def test_conformal_intervals_leave_out_missing_errors():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from run_pairs import VOPTIMAL, conformal_intervals

    rng = np.random.default_rng(8)
    # seed-constant models with missing seeds: still one score each, the old per-model mean
    errors = {k: np.repeat(rng.gamma(2, 0.01, (60, 1)), 20, axis=1) for k in (50, 100)}
    for e in errors.values():
        e[0, [1, 2]] = e[7, 19] = np.nan
    records = _seed_records(errors, VOPTIMAL)
    new = conformal_intervals(records.copy())
    np.testing.assert_array_equal(_ends(new), _ends(_intervals_from_pool(records, _per_model_mean)))
    assert np.isfinite(_ends(new)).all()

    # varying models with missing seeds, and one model with no error at all
    errors = {k: _dyadic(rng, 60, 20) for k in (50, 100)}
    for e in errors.values():
        e[0, :3] = e[11, 5] = np.nan
        e[2] = np.nan
    records = _seed_records(errors, VOPTIMAL)
    new = conformal_intervals(records.copy())
    np.testing.assert_array_equal(_ends(new), _ends(_intervals_by_rule(records)))
    assert np.isfinite(_ends(new)).all()
    # the model with no error contributes nothing to the other models' intervals
    without = conformal_intervals(records[records.model_id != 2].copy())
    kept = new[new.model_id != 2]
    np.testing.assert_array_equal(_ends(kept), _ends(without))


def test_lineage_groups_join_links_shared_bases_and_families():
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from efficbench_pairs import lineage_groups

    links = pd.DataFrame({"child": ["a", "b"], "parent": ["base", "base"]})
    group = lineage_groups(np.array(["a", "b", "c", "d"]), np.array([1, 2, 2, 3]), links)
    assert group["a"] == group["b"] == group["c"]
    assert group["d"] != group["a"]


def test_pick_run_skips_limited_and_incomplete_runs():
    pytest.importorskip("pyarrow")
    pytest.importorskip("huggingface_hub")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    from efficbench_parents import N_SUBJECTS, pick_run

    def run(name, n_files, size):
        return [(f"{name}/hendrycksTest-{i}.parquet", size) for i in range(n_files)]

    files = run("1-full", N_SUBJECTS, 400_000) + run("2-limited", N_SUBJECTS, 10_000)
    files += run("3-partial", 5, 400_000)
    assert {path.split("/")[0] for path in pick_run(files)} == {"1-full"}
    assert pick_run(run("only-limited", N_SUBJECTS, 10_000)) == []
    files += run("0-old", N_SUBJECTS, 400_000) + run("4-4bit", N_SUBJECTS, 400_000)
    picked = pick_run(files, lambda name: not name.endswith("bit"))  # the latest that is usable
    assert {path.split("/")[0] for path in picked} == {"1-full"}
    assert pick_run(files, lambda name: False) == []


def test_downloaded_parents_replace_rows_of_the_matrix(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/irt"))
    import efficbench_pairs as ep

    models = pd.DataFrame({"model_id": ["a", "faulty", "b"]})
    monkeypatch.setattr(ep, "load", lambda: (np.array([[0, 1], [0, 0], [1, 0]]), models, None))
    monkeypatch.setattr(ep, "PARENTS", tmp_path)
    np.save(tmp_path / "responses.npy", np.array([[1, 1], [0, 1]], dtype=np.int8))
    pd.DataFrame({"model_id": ["new", "faulty"]}).to_csv(tmp_path / "models.csv", index=False)
    Y, names, _, _ = ep.load_with_parents()
    assert names.tolist() == ["a", "b", "new", "faulty"]
    assert Y.tolist() == [[0, 1], [1, 0], [1, 1], [0, 1]]


def test_change_target_gives_the_variance_of_the_score_change():
    rng = np.random.default_rng(5)
    alpha, beta = rng.normal(1, 0.3, (2000, 2)), rng.normal(size=2000)
    theta, shift = rng.normal(size=2), np.array([0.01, -0.02])
    change = (expit((theta + shift) @ alpha.T - beta) - expit(theta @ alpha.T - beta)).mean()
    assert shift @ change_target(alpha, beta, theta) @ shift == pytest.approx(change**2, rel=0.05)


def test_parent_context_prior_is_the_parent_plus_training_shifts():
    problem = simulate_family(np.random.default_rng(6), n_pairs=1, n_items=300)[0]
    shifts = np.random.default_rng(7).normal(0.2, 0.1, (30, 1))
    ctx = parent_context(problem, shifts)
    assert ctx["theta"].mean(0) == pytest.approx(problem["theta_parent"] + shifts.mean(0))
    assert ctx["prior_cov"][0, 0] == pytest.approx(shifts.var(ddof=1), rel=1e-3)


def test_prior_centre_reproduces_the_training_pairs_average_change():
    problems = simulate_family(np.random.default_rng(10), n_pairs=20)
    mean, _ = learn_prior(problems)
    implied = [(expit(p["offset"] + p["X"] @ mean) - p["y_parent"]).mean() for p in problems]
    true = [p["true_change"] for p in problems]
    assert np.mean(implied) == pytest.approx(np.mean(true), abs=1e-3)


def test_cauchy_prior_keeps_a_large_shift_that_a_gaussian_prior_shrinks(monkeypatch):
    rng = np.random.default_rng(11)
    n_items = 2000
    alpha, beta = rng.normal(1, 0.3, (n_items, 1)), rng.normal(size=n_items)
    codes, train_theta = np.zeros(n_items, dtype=int), rng.normal(size=(100, 1))

    def pair(shift):
        theta = rng.normal()
        parent = (rng.random(n_items) < expit(theta * alpha[:, 0] - beta)).astype(float)
        child = (rng.random(n_items) < expit((theta + shift) * alpha[:, 0] - beta)).astype(float)
        return pair_problem(parent, child, alpha, beta, train_theta, codes, 1)

    # training fine-tunes barely move; the tested ones move far (about +20 points)
    prior = learn_prior([pair(rng.normal(0, 0.05)) for _ in range(20)])
    tests = [(pair(1.0), rng.permutation(n_items)[:200]) for _ in range(15)]
    errors = {}
    for name, nu in (("cauchy", 1), ("gaussian", 1e9)):  # a huge nu is effectively Gaussian
        monkeypatch.setattr(pairs_module, "SHIFT_NU", nu)
        errors[name] = np.mean([model_change(p, it, prior) - p["true_change"] for p, it in tests])
    assert abs(errors["cauchy"]) < 0.01
    assert errors["gaussian"] < -0.02


def test_predictions_average_over_uncertainty_so_they_are_less_extreme():
    problems = simulate_family(np.random.default_rng(12), n_pairs=10)
    prior = learn_prior(problems[:8])
    problem = problems[9]
    few = np.arange(5)
    p = predict_child(problem, few, prior)
    plug_in = expit(problem["offset"] + problem["X"] @ prior[0])
    assert np.abs(p - 0.5).mean() < np.abs(plug_in - 0.5).mean()


def test_parent_design_does_not_depend_on_the_child():
    rng = np.random.default_rng(13)
    problem = simulate_family(rng, n_pairs=1, n_items=400)[0]
    shifts = rng.normal(0, 0.1, (20, 1))
    items = parent_design(problem, shifts, 30)
    flipped = {**problem, "y_child": 1 - problem["y_child"]}
    assert len(set(items)) == 30
    assert np.array_equal(items, parent_design(flipped, shifts, 30))


def test_a_panel_has_k_items_when_a_stratum_is_smaller_than_its_share():
    assert power_allocation(np.repeat([0, 1], [5, 995]), 100, 0) == {0: 5, 1: 95}
    assert power_allocation(np.repeat([0, 1, 2], [3, 40, 957]), 300, 0) == {0: 3, 1: 40, 2: 257}
