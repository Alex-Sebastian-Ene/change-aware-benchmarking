"""Read-out of run_stopping_wor.py (without-replacement confidence sequences), per dataset,
design and band.

Reads `results/irt/pairs/efficbench_mmlu_<mode>_stopping2/` (`stopping.csv`, `widths.csv`,
`power.csv`; from run_stopping_wor.py), and `..._intervals/` and `..._stopping/` for the checks
against the fixed-k normal intervals and the with-replacement run's flip-strata rows. Prints to
stdout: the decision table, the by-band table, the price of anytime validity and the equal-power
cost.

    uv run --group irt python scripts/irt/pairs/readout_stopping_wor.py extended|ownruns|testbed
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from judging import PAIR  # noqa: E402
from locations import PAIRS as P  # noqa: E402

MODE = sys.argv[1]
OUT = P / f"efficbench_mmlu_{MODE}_stopping2"
ORDER = [
    "CS betting (WoR)|2000",
    "CS betting (WoR)|N",
    "CS EB (WoR)|2000",
    "CS EB (WoR)|N",
    "normal, every look|2000",
    "normal, every look|N",
    "normal, fixed k=100|100",
    "normal, fixed k=500|500",
    "normal, fixed k=1000|1000",
    "normal, fixed k=2000|2000",
    "CS betting (WR)|2000",
    "CS PrPl-EB (WR)|2000",
    "CS PrPl-EB (WR)|N",
    "normal, every look (WR)|2000",
    "normal, fixed k=100 (WR)|100",
    "normal, fixed k=500 (WR)|500",
    "normal, fixed k=1000 (WR)|1000",
    "normal, fixed k=2000 (WR)|2000",
]
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 40)

r = judging.read_stopping(OUT, MODE)

# checks: fixed-k normal = random + paired; flip-strata rows = the _stopping run's
old = pd.read_csv(
    P / f"efficbench_mmlu_{MODE}_intervals/predictions.csv",
    low_memory=False,
    usecols=["model_id", "parent", "method", "k", "seed", "low_95", "high_95"],
)
old = old[old.method == "random + paired"]
for k in (100, 500):
    a = r[(r.design == "uniform") & (r.rule == f"normal, fixed k={k}")].set_index(
        ["model_id", "parent", "seed"]
    )[["low", "high"]]
    b = (
        old[old.k == k]
        .set_index(["model_id", "parent", "seed"])[["low_95", "high_95"]]
        .reindex(a.index)
    )
    print(
        f"check: fixed k={k} normal vs random + paired 95% interval, {len(a)} rows, largest "
        "|difference| "
        f"{np.nanmax(np.abs(a.to_numpy() - b.to_numpy())):.1e}, unmatched "
        f"{int(b.isna().any(axis=1).sum())}"
    )
st = pd.read_csv(P / f"efficbench_mmlu_{MODE}_stopping/stopping.csv", low_memory=False)
names = {
    "CS (PrPl-EB)": "CS PrPl-EB (WR)",
    "CS (betting)": "CS betting (WR)",
    "normal, every look": "normal, every look (WR)",
    "normal, fixed k=100": "normal, fixed k=100 (WR)",
    "normal, fixed k=500": "normal, fixed k=500 (WR)",
    "normal, fixed k=1000": "normal, fixed k=1000 (WR)",
}
s = st[st.design != "uniform"].assign(rule=lambda x: x.rule.map(names))
keys = ["model_id", "parent", "design", "rule", "cap", "seed"]
a = r[r.design != "uniform"].merge(s, on=keys, suffixes=("", "_old"))
if len(a):
    print(
        f"check: flip-strata rows vs run_stopping: {len(a)} matched; n_used equal "
        f"{bool(np.all(a.n_used == a.n_used_old))}, "
        f"verdicts equal {bool(np.all(a.verdict == a.verdict_old))}, largest bound difference "
        f"{np.nanmax(np.abs(np.r_[a.low - a.low_old, a.high - a.high_old])):.1e}"
    )

subsets = judging.subsets(
    MODE,
    r.kind,
    ownruns={
        "own fine-tune + twin, mapped (1.5B, 7B)": r.kind.isin(["own fine-tune", "twin"])
        & r.mapped,
        "own fine-tune + twin, all": r.kind.isin(["own fine-tune", "twin"]),
        "efficbench fine-tuned": "fine-tuned",
    },
    efficbench="efficbench fine-tuned",
)

w = pd.read_csv(OUT / "widths.csv")
w["ratio"] = w.cs_width / w.normal_width
pw = pd.read_csv(OUT / "power.csv")
pw["band"] = judging.stop_band(pw.true_change)


def on_pairs(df, pairs):
    """The rows of `df` whose pair is in `pairs`."""
    return df[df.set_index(PAIR).index.isin(pairs)]


for name, mask in subsets.items():
    sub = r[mask]
    if sub.empty:
        continue
    judging.stopping_tables(name, sub, ORDER)
    pairs = sub.drop_duplicates(PAIR).set_index(PAIR).index
    print(
        "--- price of anytime validity: CS width / fixed-n normal width on the same draws (median "
        "over pairs)"
    )
    ratio = on_pairs(w, pairs).groupby(["design", "rule", "n"]).ratio.median()
    print(ratio.unstack("n").round(2).to_string())

    print(
        "--- equal-power cost (cap 2,000): CS mean questions, its 'changed' share, and the "
        "smallest fixed k "
        "(25-question grid, normal) from which the fixed-k 'changed' share in the band stays at or "
        "above it; bands where the CS calls under 10% skipped"
    )
    curve = on_pairs(pw, pairs).groupby(["design", "band", "k"], observed=True).share_changed.mean()
    out = []
    for (design, rule_cap), cs in sub[
        sub.rule_cap.isin(
            [
                "CS betting (WoR)|2000",
                "CS EB (WoR)|2000",
                "CS betting (WR)|2000",
                "CS PrPl-EB (WR)|2000",
            ]
        )
    ].groupby(["design", "rule_cap"]):
        for b, c in cs.groupby("band", observed=True):
            if b == "<=1":
                continue
            share = (c.verdict == "changed").mean()
            cur = curve.loc[design, b] if (design, b) in curve.index.droplevel("k") else None
            if cur is None or share < 0.1:
                continue
            # the smallest k from which the fixed-k share stays at or above the CS's
            below = cur[cur < share - 1e-12].index
            k_eq = cur.index[cur.index > below.max()].min() if len(below) else cur.index.min()
            out.append(
                {
                    "design": design,
                    "rule": rule_cap,
                    "band": b,
                    "pairs": c.model_id.nunique(),
                    "cs_mean_n": round(c.n_used.mean()),
                    "cs_changed": round(share, 2),
                    "fixed_k_same_power": k_eq if pd.notna(k_eq) else "> 2000",
                    "ratio": round(c.n_used.mean() / k_eq, 2) if pd.notna(k_eq) else np.nan,
                }
            )
    if out:
        print(pd.DataFrame(out).to_string(index=False))
