"""Steps 4-6 of the efficbench pair read-out (the extended run, 97 pairs).

Reads `results/irt/pairs/efficbench_mmlu_extended/` (`pairs.csv`, `summary.csv`,
`predictions.csv`, `heldout_losses.csv`, `checks.csv`, `paired.csv`), written by
`scripts/irt/efficbench_pairs.py`, and the efficbench answer matrix through
`efficbench_pairs.load_with_parents` for the flip rates. Prints to stdout; writes nothing.

- `flips`: flip rates and true changes per pair kind, and the items needed for a +/-delta interval.
- `read <delta>`: the method table at k = 100 for the fine-tuned pairs, the fold t-intervals
  against `random + paired`, and the delta verdicts.

    uv run --group irt python scripts/irt/pairs/readout_extended.py flips
    uv run --group irt python scripts/irt/pairs/readout_extended.py read 0.01
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import run_folder  # noqa: E402  (also puts scripts/irt on the path)

OUT = run_folder("extended")
FOCUS, K, PAIRED = "fine-tuned", 100, "random + paired"
pd.set_option("display.width", 200, "display.max_columns", 30)


def flip_table():
    from efficbench_pairs import load_with_parents

    Y, names, _, out = load_with_parents()
    assert out == OUT.name, out
    index = {n: i for i, n in enumerate(names)}
    pairs = pd.read_csv(OUT / "pairs.csv")
    yp = Y[[index[p] for p in pairs.parent]]
    yc = Y[[index[c] for c in pairs.child]]
    pairs["flip_rate"] = (yp != yc).mean(1)
    pairs["true_change"] = (yc - yp).mean(1)
    pairs["n_items"] = Y.shape[1]
    return pairs


def flips():
    pairs = flip_table()
    for kind, g in [("all", pairs), *pairs.groupby("kind")]:
        f = g.flip_rate
        print(
            f"{kind}: n={len(g)}  flip rate min {f.min():.4f}  median {f.median():.4f}  "
            f"max {f.max():.4f}  (q10 {f.quantile(0.1):.4f}, q90 {f.quantile(0.9):.4f})"
        )
    print(f"|true change| (pp): {pairs.true_change.abs().describe().mul(100).round(2).to_dict()}")
    fine = pairs[pairs.kind == FOCUS]
    for d in (0.01, 0.02, 0.03):
        n = (1.96 / d) ** 2 * (fine.flip_rate - fine.true_change**2)
        n_fpc = n / (1 + n / fine.n_items)
        print(
            f"delta {d:.2f}: items for +-delta 95% half-width (fine-tuned), "
            f"min {n_fpc.min():.0f} median {n_fpc.median():.0f} max {n_fpc.max():.0f}; "
            f"pairs with |change| <= delta: {(fine.true_change.abs() <= d).sum()} of {len(fine)}"
        )
    hw = 1.96 * np.sqrt(fine.flip_rate / K)
    print(
        f"k={K} 95% half-width 1.96*sqrt(f/k) (pp): min {hw.min() * 100:.2f} "
        f"median {hw.median() * 100:.2f} max {hw.max() * 100:.2f}"
    )
    print(
        pairs.sort_values("flip_rate")[
            ["child", "parent", "kind", "flip_rate", "true_change"]
        ].to_string()
    )


def read(delta):
    summary = pd.read_csv(OUT / "summary.csv")
    records = pd.read_csv(OUT / "predictions.csv")
    losses = pd.read_csv(OUT / "heldout_losses.csv")
    checks = pd.read_csv(OUT / "checks.csv")
    paired = pd.read_csv(OUT / "paired.csv")
    pairs = flip_table()
    fine = pairs[pairs.kind == FOCUS]

    at = summary[(summary.kind == FOCUS) & (summary.k == K)].set_index("method")
    cols = [
        "n_pairs",
        "signed_error",
        "abs_error",
        "rmse",
        "right_direction",
        "coverage_80",
        "coverage_95",
        "width_80",
        "width_95",
    ]
    print(f"--- summary.csv, {FOCUS}, k={K} (scores as fractions)")
    print(at[cols].to_string())
    for kind in ("version step", "all"):
        sub = summary[(summary.kind == kind) & (summary.k == K)].set_index("method")
        print(f"--- summary.csv, {kind}, k={K}")
        print(sub[cols].to_string())

    for col, digits in (("signed_error", 4), ("abs_error", 4), ("coverage_95", 3)):
        print(f"--- {col} by k (fine-tuned)")
        pivot = summary[summary.kind == FOCUS].pivot(index="k", columns="method", values=col)
        print(pivot.round(digits).to_string())

    # width check: expected 2*1.96*sqrt(f/k) and the FPC version with f - change^2
    n_items = fine.n_items.iloc[0]
    expect = 2 * 1.96 * np.sqrt(fine.flip_rate / K)
    exact = 2 * 1.96 * np.sqrt((fine.flip_rate - fine.true_change**2) / K * (1 - K / n_items))
    print(
        f"--- expected paired width_95 at k={K}: 2*1.96*sqrt(f/k) mean {expect.mean():.4f}; "
        f"with f-change^2 and FPC mean {exact.mean():.4f}; observed "
        f"{at.loc[PAIRED, 'width_95']:.4f}"
    )

    # coverage of the paired and corrected intervals by flip-rate third (fine-tuned, k=100)
    r = records[(records.kind == FOCUS) & (records.k == K)].merge(
        pairs[["child", "parent", "flip_rate"]].rename(columns={"child": "model_id"}),
        on=["model_id", "parent"],
    )
    r["third"] = pd.qcut(r.flip_rate, 3, labels=["low flip", "mid flip", "high flip"])
    r["covered_95"] = r.true_score.between(r.low_95, r.high_95)
    r["width_95"] = r.high_95 - r.low_95
    tab = (
        r[r.method.isin([PAIRED, "random + corrected parent model", "V-optimal + IRT score gap"])]
        .groupby(["method", "third"], observed=True)
        .agg(
            pairs=("model_id", "nunique"),
            flip=("flip_rate", "mean"),
            coverage_95=("covered_95", "mean"),
            width_95=("width_95", "mean"),
        )
    )
    print("--- coverage by flip-rate third (fine-tuned, k=100)")
    print(tab.round(4).to_string())
    # per-pair coverage of paired: worst pairs
    per_pair = (
        r[r.method == PAIRED]
        .groupby("model_id")
        .agg(
            flip=("flip_rate", "first"),
            change=("true_score", "first"),
            coverage_95=("covered_95", "mean"),
        )
        .sort_values("coverage_95")
    )
    print("--- paired per-pair coverage_95, lowest five")
    print(per_pair.head().round(4).to_string())

    print("--- win rule: t-interval over fold means of abs-error difference vs paired, k=100")
    for unit in ("split", "root"):
        for kk in (K, 50, 200):
            print(f"  unit = {unit}, k = {kk}")
            rows = records[(records.kind == FOCUS) & (records.k == kk)]
            for method in at.index.drop(PAIRED):
                m, lo, hi, n = judging.t_interval(rows, method, PAIRED, unit, dropna=False)
                print(
                    f"  {method:35s} delta {m * 100:+.3f} pp  95% t-CI [{lo * 100:+.3f}, "
                    f"{hi * 100:+.3f}]  units {n}  wins: {hi < 0}"
                )
    print("--- paired.csv (bootstrap, for reference)")
    print(paired[paired.k == K].to_string())

    print("--- heldout_losses.csv (fine-tuned): mean log loss per child model")
    lf = losses[losses.kind == FOCUS].pivot_table(
        index="model_id", columns="model", values="log_loss"
    )
    print(lf.mean().round(5).to_string())
    gains = pd.DataFrame(
        {
            "parent answers gain": lf["ability shift"] - lf["+ parent answers"],
            "subject drift gain": lf["+ parent answers"] - lf["+ subject drift"],
        }
    )
    print(gains.describe().round(5).to_string())
    print("share of pairs with gain >= 0.01:", (gains >= 0.01).mean().round(3).to_dict())

    print("--- checks.csv")
    print(checks.to_string())

    print(f"--- step 6: false alarms, delta = {delta}")
    for kind in (FOCUS, "all"):
        null = judging.null_rows(records if kind == "all" else records[records.kind == kind], delta)
        for method, g in null[null.k == K].groupby("method"):
            per_pair = g.groupby("model_id").alarm.mean()
            print(
                f"{kind:10s} {method:35s} k={K}: null pairs {g.model_id.nunique()}, "
                f"rows {len(g)}, alarms {g.alarm.sum()} ({g.alarm.mean():.4f}); "
                f"pairs with any alarm {(per_pair > 0).sum()}"
            )
    print("--- false alarms at every k (fine-tuned)")
    null = judging.null_rows(records[records.kind == FOCUS], delta)
    print(
        null.groupby(["method", "k"])
        .agg(
            rows=("alarm", "size"),
            alarms=("alarm", "sum"),
            rate=("alarm", "mean"),
            within_verdict=("within", "mean"),
        )
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    {"flips": flips, "read": lambda: read(float(sys.argv[2]))}[sys.argv[1]]()
