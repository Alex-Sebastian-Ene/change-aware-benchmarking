"""Calibrate the capability index: fit Epoch's official Bayesian ECI to our own bank of models.

The index treats MMLU-Pro's 14 subjects as its benchmarks. Every fold of pro_data gets its own fit,
on fully evaluated models that are not related to the fold's test models; `pro_own` leaves out the
families of the team's runs. The result is what cabench.index needs: draws of every subject's
difficulty, slope and noise, on a scale where the bank's average model is 100 and a standard
deviation is 10.

Run: uv run --group irt --group matrix --group eci python scripts/irt/index_bank.py pro pro_own
"""

import os
import sys

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")  # numba: the C compiler flags fail on new Macs

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pro_data  # noqa: E402
from efficbench import ROOT  # noqa: E402

OUT = ROOT / "results/irt/eci"
N_MODELS, N_DRAWS = 300, 200


def plain(name):
    """A model's name as it is on every leaderboard: lower case, owner__model."""
    name = str(name).split("huggingface.co/")[-1].strip("/").split("@")[0]
    return name.replace("/", "__").lower()


def floors(names):
    """The score of random guessing on each subject."""
    q = pd.read_csv(pro_data.FINETUNE / "questions.csv", low_memory=False)
    q = q[q.set == "mmlu_pro"]
    return (1 / q.options).groupby(q.subject).mean()[names].to_numpy()


def bank_scores(fold):
    """Full scores, models x subjects, of a fold's bank."""
    rows, area = fold["bank"], fold["area"]
    scores = {s: fold["Y"][np.ix_(rows, area == s)].mean(1) for s in sorted(set(area))}
    return pd.DataFrame(scores, index=[plain(n) for n in fold["names"][rows]])


def long_table(scores, floor):
    """The official fit's input, with normalised scores."""
    d = scores.rename_axis("Model").reset_index().melt("Model", var_name="benchmark")
    d["performance"] = (d.value - d.benchmark.map(floor)) / (1 - d.benchmark.map(floor))
    d = d[["Model", "benchmark", "performance"]].dropna()
    d["performance"] = d.performance.clip(0, 1)
    # Epoch's rule for an index of one domain: at least two scores that are not at an end
    inside = d[d.performance.between(0.05, 0.95)].groupby("Model").size()
    d = d[d.Model.isin(inside[inside >= 2].index)].reset_index(drop=True)
    return d.assign(model_id=d.Model, benchmark_id=d.benchmark)


def calibrate(table, names, seed=0):
    """Draws of the index's parameters, and every bank model's index."""
    from eci import fit_bayesian_eci

    order = table.groupby("Model").performance.mean().sort_values().index
    low, high = order[len(order) // 10], order[-len(order) // 10]  # only fixes a scale for the fit
    models, _, draws = fit_bayesian_eci(
        table, anchor_model_low=low, anchor_model_high=high, random_seed=seed, progressbar=False
    )
    last = draws["attempts"][-1]
    print(f"  {table.Model.nunique()} models, {table.benchmark.nunique()} benchmarks: "
          f"{last['divergences']} divergences, r_hat {last['max_rhat']:.3f}, "
          f"least ESS {last['min_ess']:.0f}", flush=True)  # fmt: skip
    if last["max_rhat"] > 1.05:
        raise RuntimeError("the fit did not converge, so its parameters mean nothing")
    keep = np.linspace(0, len(draws["eci"]) - 1, N_DRAWS).astype(int)
    eci = draws["eci"][keep]
    mean, sd = eci.mean(1, keepdims=True), eci.std(1, keepdims=True)
    column = [draws["benchmark_names"].index(n) for n in names]
    index = 100 + 10 * (eci - mean) / sd
    return {
        "difficulty": 100 + 10 * (draws["edi"][keep][:, column] - mean) / sd,
        "slope": draws["slope"][keep][:, column] * sd / 10,
        "sigma": draws["sigma"][keep][:, column],
    }, pd.Series(index.mean(0), index=draws["model_names"])


def fold_bank(fold):
    scores = bank_scores(fold)
    scores = scores[~scores.index.duplicated()]
    names, floor = list(scores.columns), floors(scores.columns)
    table = long_table(scores, dict(zip(names, floor, strict=True)))
    core = set(np.random.default_rng(0).permutation(table.Model.unique())[:N_MODELS])
    bank, index = calibrate(table[table.Model.isin(core)].reset_index(drop=True), names)
    return {**bank, "floor": floor, "names": np.array(names)}, index


FOLDS = {
    "pro": pro_data.pro,
    "pro_own": lambda: [pro_data.own_runs(np.empty((0, len(pro_data.subjects()))), [], [])],
}


def load_bank(source, fold):
    """(parameters, subjects) of the bank that a source's fold uses: the team's runs and the damaged
    models share one."""
    name = "pro" if source.startswith(("pro", "built")) else "pro_own"
    bank = dict(np.load(OUT / f"bank_{name}_{fold}.npz"))
    return {n: v.astype(float) for n, v in bank.items() if n != "names"}, list(bank["names"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for source in sys.argv[1:]:
        for number, fold in enumerate(FOLDS[source]()):
            bank, index = fold_bank(fold)
            name = f"bank_{source}_{number}"
            np.savez(OUT / f"{name}.npz", **bank)
            index.rename("index").to_csv(OUT / f"{name}_models.csv")


if __name__ == "__main__":
    main()
