"""Read-out for the own-runs and test-bed pair runs (same rules as the efficbench read-out).

Reads `results/irt/pairs/efficbench_mmlu_<mode>/` (from run_own_pairs.py) and rebuilds the
answer matrix through run_own_pairs (so it needs the fine-tune package for `ownruns` and the test
bed for `testbed`; see locations.py). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/readout_own_pairs.py ownruns|testbed 0.01
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODE, DELTA = sys.argv[1], float(sys.argv[2])
# this folder and scripts/irt
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import efficbench_pairs as ep  # noqa: E402
import judging  # noqa: E402
import run_own_pairs as op  # noqa: E402

OUT = op.run_folder(MODE)
K, PAIRED = 100, "random + paired"
WITH_INTERVALS = [PAIRED, "random + corrected parent model", "V-optimal + IRT score gap"]
pd.set_option("display.width", 220, "display.max_columns", 30)


def flip_table(pairs):
    Y, names, _, _ = ep.load_with_parents()
    correct, ours, mapping, _ = op.own_pairs() if MODE == "ownruns" else op.testbed_pairs()
    Y = np.vstack([Y[:, mapping.item_idx.to_numpy()], correct])
    index = {n: i for i, n in enumerate(np.r_[names, ours])}
    yp, yc = Y[[index[p] for p in pairs.parent]], Y[[index[c] for c in pairs.child]]
    return pairs.assign(
        flip_rate=(yp != yc).mean(1), true_change=(yc - yp).mean(1), n_items=Y.shape[1]
    )


def main():
    summary = pd.read_csv(OUT / "summary.csv")
    records = pd.read_csv(OUT / "predictions.csv")
    losses = pd.read_csv(OUT / "heldout_losses.csv")
    checks = pd.read_csv(OUT / "checks.csv")
    pairs = flip_table(pd.read_csv(OUT / "pairs.csv"))
    kinds = list(pairs.kind.value_counts().index)
    ladder = pairs.assign(
        ladder=np.where(pairs.kind.str.startswith("stage"), pairs.evidence, pairs.child)
    )[["child", "parent", "ladder"]]
    records = records.merge(ladder.rename(columns={"child": "model_id"}), on=["model_id", "parent"])

    print("=== flip rates (share of items where parent and child answers differ)")
    for kind, g in pairs.groupby("kind"):
        f, c = g.flip_rate * 100, g.true_change * 100
        print(
            f"{kind:14s} n={len(g):3d}  flip min {f.min():5.2f}  median {f.median():5.2f}  "
            f"max {f.max():5.2f} %   |change| median {c.abs().median():.2f}  max "
            f"{c.abs().max():.2f} pts  "
            f"within +/-delta: {(c.abs() <= DELTA * 100).sum()}"
        )
    twins = pairs[pairs.kind == "twin"]
    if len(twins):
        print(
            twins[["child", "flip_rate", "true_change"]]
            .assign(
                flip_rate=lambda d: (d.flip_rate * 100).round(2),
                true_change=lambda d: (d.true_change * 100).round(2),
            )
            .to_string()
        )

    cols = [
        "n_pairs",
        "signed_error",
        "abs_error",
        "rmse",
        "right_direction",
        "coverage_80",
        "coverage_95",
        "width_95",
    ]
    print(f"\n=== summary.csv at k={K}, in points (coverage as share)")
    for kind in kinds + ["all"]:
        s = summary[(summary.kind == kind) & (summary.k == K)].set_index("method")[cols].copy()
        for c in ("signed_error", "abs_error", "rmse", "width_95"):
            s[c] = (s[c] * 100).round(2)
        print(f"--- {kind}")
        print(s.round(3).to_string())

    print("\n=== signed error (points) by k")
    piv = summary.pivot_table(index=["kind", "k"], columns="method", values="signed_error") * 100
    print(piv.round(2).to_string())
    print("\n=== coverage_95 by k (interval methods)")
    piv = summary.pivot_table(index=["kind", "k"], columns="method", values="coverage_95")
    print(piv[[m for m in WITH_INTERVALS if m in piv]].round(3).to_string())

    print(f"\n=== paired width_95 at k={K}: observed vs 2*1.96*sqrt(f/k)")
    for kind, g in pairs.groupby("kind"):
        obs = summary[(summary.kind == kind) & (summary.k == K) & (summary.method == PAIRED)]
        expect = (2 * 1.96 * np.sqrt(g.flip_rate / K)).mean()
        print(
            f"{kind:14s} observed {obs.width_95.iloc[0] * 100:.2f}  expected {expect * 100:.2f} pts"
        )

    r = records[records.k == K].merge(
        pairs[["child", "parent", "flip_rate"]].rename(columns={"child": "model_id"}),
        on=["model_id", "parent"],
    )
    r["covered_95"] = r.true_score.between(r.low_95, r.high_95)
    print(f"\n=== coverage_95 by flip-rate third within kind, k={K}")
    for kind, g in r[r.method.isin(WITH_INTERVALS)].groupby("kind"):
        if g.model_id.nunique() < 6:
            continue
        g = g.assign(third=pd.qcut(g.flip_rate, 3, labels=["low", "mid", "high"]))
        t = g.groupby(["method", "third"], observed=True).covered_95.mean().unstack()
        print(f"--- {kind}\n{t.round(3).to_string()}")

    print(
        "\n=== win rule: t-interval of abs-error difference vs paired (negative = better), points"
    )
    sets = {k: [k] for k in kinds}
    if MODE == "ownruns":
        sets["fine-tuned + own fine-tune"] = ["fine-tuned", "own fine-tune"]
    else:
        sets["all stages"] = [k for k in kinds if k.startswith("stage")]
    methods = [m for m in summary.method.unique() if m != PAIRED]
    units = ("split", "root") if MODE == "ownruns" else ("split", "root", "ladder")
    labels = {
        "split": "fold means (logged rule)",
        "root": "lineage-group means (supplementary)",
        "ladder": "chain means (supplementary; chains share their fold's item fit)",
    }
    for unit in units:
        label = labels[unit]
        print(f"--- {label}, k={K}")
        for name, ks in sets.items():
            sub = records[records.kind.isin(ks) & (records.k == K)]
            for method in methods:
                m, lo, hi, n = judging.t_interval(sub, method, PAIRED, unit, dropna=False)
                win = "wins" if hi < 0 else ("df<1" if np.isnan(hi) else "no")
                print(
                    f"  {name:27s} {method:33s} {m * 100:+6.2f} [{lo * 100:+6.2f}, "
                    f"{hi * 100:+6.2f}]  "
                    f"units {n}  {win}"
                )

    print("\n=== heldout_losses: mean log loss per kind")
    lf = losses.pivot_table(
        index=["kind", "model_id", "parent"], columns="model", values="log_loss"
    )
    gains = pd.DataFrame(
        {
            "ability shift": lf["ability shift"],
            "parent answers gain": lf["ability shift"] - lf["+ parent answers"],
            "subject drift gain": lf["+ parent answers"] - lf["+ subject drift"],
        }
    )
    print(gains.groupby("kind").agg(["mean", "median"]).round(4).to_string())
    print(
        (gains[["parent answers gain", "subject drift gain"]] >= 0.01)
        .groupby("kind")
        .mean()
        .round(3)
        .rename(columns=lambda c: c + " >= 0.01")
        .to_string()
    )

    print("\n=== checks.csv (efficbench fine-tuned only; read, not trusted)")
    print(checks.to_string())

    print(f"\n=== step 6: false alarms, delta = {DELTA}, rows where |true change| <= delta")
    nulls = judging.null_rows(records, DELTA)
    groups = {"all": nulls}
    for kind in kinds:
        groups[kind] = nulls[nulls.kind == kind]
    if MODE == "ownruns":
        groups["efficbench (fine-tuned + version step)"] = nulls[
            nulls.kind.isin(["fine-tuned", "version step"])
        ]
    for name, g in groups.items():
        for method in WITH_INTERVALS:
            gm = g[(g.method == method) & (g.k == K)]
            if gm.empty:
                continue
            per_pair = gm.groupby(["model_id", "parent"]).alarm.mean()
            print(
                f"  {name:40s} {method:33s} k={K}: null pairs {len(per_pair):3d}, "
                f"alarms {gm.alarm.sum():4d}/{len(gm):5d} ({gm.alarm.mean():.4f}), "
                f"pairs with any alarm {(per_pair > 0).sum()}"
            )
    if MODE == "testbed":
        stage1 = pairs[pairs.kind == "stage 1"]
        print(
            f"stage 1: {(stage1.true_change.abs() <= DELTA).sum()} of {len(stage1)} pairs within "
            "+/-delta; "
            f"by base: {stage1[stage1.true_change.abs() <= DELTA].parent.value_counts().to_dict()}"
        )
    print("--- false-alarm rate by k (twins and stage 1)")
    for kind in ("twin", "stage 1"):
        g = nulls[nulls.kind == kind]
        if g.empty:
            continue
        t = g.groupby(["method", "k"]).agg(
            rows=("alarm", "size"),
            alarms=("alarm", "sum"),
            rate=("alarm", "mean"),
            within=("within", "mean"),
        )
        print(f"--- {kind}\n{t.round(4).to_string()}")
    alarms = nulls[nulls.alarm & (nulls.k == K)]
    if MODE == "testbed":
        alarms = alarms[alarms.kind == "stage 1"]
    if len(alarms):
        print("--- alarm pairs at k=100 (first row per pair/method)")
        a = alarms.groupby(["kind", "method", "model_id"]).agg(
            change=("true_score", "first"), est=("pred_score", "mean"), rows=("alarm", "size")
        )
        print((a.assign(change=a.change * 100, est=a.est * 100)).round(2).to_string())


if __name__ == "__main__":
    main()
