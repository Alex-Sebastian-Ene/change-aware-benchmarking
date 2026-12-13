"""Read-out of the flip-strata run (run_flip_strata.py).

k = 100, t over fold means, under-coverage fails, delta = 1.

Reads `results/irt/pairs/efficbench_mmlu_<mode>_flips/` (from run_flip_strata.py) and, for the
check that the uniform rows match, `..._intervals/` (from run_intervals.py). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/readout_flip_strata.py extended|ownruns|testbed
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from judging import PAIR  # noqa: E402
from locations import PAIRS as PAIRS_DIR  # noqa: E402

MODE = sys.argv[1]
OUT, OLD = (
    PAIRS_DIR / f"efficbench_mmlu_{MODE}_flips",
    PAIRS_DIR / f"efficbench_mmlu_{MODE}_intervals",
)
K, DELTA = 100, 0.01
UP, UC = "random + paired", "random + corrected parent model"
PS, CS, G, X = (
    "random + paired, flip strata",
    "random + corrected, flip strata",
    ", shared guard",
    " (cross-lineage map)",
)
SUFFIX = X if MODE == "extended" else ""
METHODS = [UP, PS + SUFFIX, PS + G + SUFFIX, UC, CS + SUFFIX, CS + G + SUFFIX]
COLS = ["pred_score", "low_80", "high_80", "low_95", "high_95"]
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 70)

r = pd.read_csv(OUT / "predictions.csv", low_memory=False)
print(f"##### {MODE}: {r.groupby(PAIR).ngroups} pairs")

# reproduction of the uniform methods against the first interval run
keys = ["split", "model_id", "parent", "method", "k", "seed"]
old = pd.read_csv(OLD / "predictions.csv", low_memory=False, usecols=[*keys, *COLS])
a = r[r.method.isin([UP, UC])].set_index(keys)[COLS].sort_index()
b = old[old.method.isin([UP, UC])].set_index(keys)[COLS].sort_index()
same = a.index.equals(b.index)
print(
    f"uniform paired and corrected vs {OLD.name}: same rows {same}, largest difference "
    f"{np.nanmax(np.abs(a.to_numpy() - b.to_numpy())) if same else float('nan'):.2e}"
)

label = r[r.method == PS + SUFFIX].groupby(PAIR).map.first().rename("map_label")
r = r.merge(label.reset_index(), on=PAIR, how="left")
r["mapped"] = r.map_label.fillna("uniform fallback") != "uniform fallback"
print("maps:", r.drop_duplicates(PAIR).groupby(["kind", "map_label"]).size().to_dict())

judging.add_intervals(r)
r["width_noguard"] = judging.width_noguard(r, MODE, [UP, UC])
r["band"] = judging.band(r.true_score)
r["hit"] = judging.detected(r.true_score, r.low_95, r.high_95, DELTA)

subsets = judging.subsets(
    MODE,
    r.kind,
    ownruns={
        "own fine-tune, mapped (1.5B, 7B)": (r.kind == "own fine-tune") & r.mapped,
        "twin, mapped": (r.kind == "twin") & r.mapped,
        "own fine-tune, fallback": (r.kind == "own fine-tune") & ~r.mapped,
    },
)
if MODE == "testbed":
    for base in ("qwen2.5-1.5b", "qwen2.5-7b"):
        for s in (1, 4):
            subsets[f"stage {s}, {base}"] = (r.kind == f"stage {s}") & r.parent.str.startswith(base)

print(f"\n=== bias, coverage, median width at k={K} (points)")
for name, mask in subsets.items():
    print(f"--- {name}\n{judging.bias_table(r[mask & (r.k == K)], METHODS).to_string()}")

for unit, text in judging.win_units(r, MODE):
    print(
        f"\n=== win rule vs {UP} at k={K}, {text} (points); in brackets: vs the same estimator "
        "uniform"
    )
    for name, mask in subsets.items():
        sub = r[mask & (r.k == K)]
        print(f"--- {name}")
        for method in METHODS[1:]:
            m, lo, hi, n = judging.t_interval(sub, method, UP, unit)
            extra = ""
            if method.startswith("random + corrected") and method != UC:
                m2, lo2, hi2, _ = judging.t_interval(sub, method, UC, unit)
                extra = (
                    f"   [vs uniform corrected: {m2 * 100:+.2f} "
                    f"({lo2 * 100:+.2f}, {hi2 * 100:+.2f})]"
                )
            print(
                f"  {method:62s} {m * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}] units {n:3d} "
                f"{judging.verdict(lo, hi, n)}{extra}"
            )

print(
    f"\n=== step 6 false alarms at k={K}: |true| <= delta and the 95% interval entirely outside "
    "+/-delta"
)
judging.print_false_alarms(
    judging.null_rows(r[r.k == K], DELTA),
    subsets,
    METHODS,
    "  {method:62s} alarms {alarms:4d}/{rows:5d} ({rate:.4f}); pairs {flagged}",
    skip_empty=False,
)

w = r.groupby(["method", "k", *PAIR]).width_95.mean()
rows = []
for name, mask in subsets.items():
    idx = pd.MultiIndex.from_frame(r[mask].drop_duplicates(PAIR)[PAIR])
    for method in METHODS:
        if method in (UP, UC):
            continue
        own = UP if method.startswith("random + paired") else UC
        for k in sorted(r.k.unique()):
            den = w[own, k].reindex(idx)
            strat = r[mask & (r.method == method) & (r.k == k)].groupby(PAIR)
            ng = strat.width_noguard.mean().reindex(idx)
            ng_u = r[mask & (r.method == own) & (r.k == k)].groupby(PAIR).width_noguard.mean()
            rows.append(
                {
                    "subset": name,
                    "method": method,
                    "k": k,
                    "deff_realised": ((w[method, k].reindex(idx) / den) ** 2).median(),
                    "deff_noguard": ((ng / den) ** 2).median(),
                    "deff_noguard_both": ((ng / ng_u.reindex(idx)) ** 2)
                    .replace(np.inf, np.nan)
                    .median(),
                    "deff_expected (true D)": strat.deff_true.first().median(),
                }
            )
for col, text in (
    (
        "deff_realised",
        "\n=== realised design effect: (median over pairs of mean width / uniform's)^2, and the "
        "expected one from true D",
    ),
    ("deff_noguard", "same draws without any guard (var_noguard), against uniform with its +1:"),
    (
        "deff_noguard_both",
        "like for like, no guard on either side (s_h^2/n_h against s^2/n, same draws; unreliable "
        "below k = 100):",
    ),
    ("deff_expected (true D)", "expected (true D, no guard):"),
):
    print(text)
    print(
        pd.DataFrame(rows)
        .pivot_table(index=["subset", "method"], columns="k", values=col)
        .round(3)
        .to_string()
    )

print(
    "\n=== detection by true-change band: share of rows whose 95% interval clears +/-delta on the "
    "right side"
)
judging.print_detection(r, subsets, METHODS)

print("\n=== detection floor: smallest band with >= 80% detection, by method and k")
for name, mask in subsets.items():
    sub = r[mask & r.band.notna()]
    if sub.empty:
        continue
    hit = sub.groupby(["method", "k", "band"], observed=True).hit.mean().unstack("band")
    floor = hit.apply(
        lambda row, hit=hit: next(
            (
                b
                for b in hit.columns
                if row[b] >= 0.8
                and all(
                    row[c] >= 0.8 for c in hit.columns[hit.columns.get_loc(b) :] if pd.notna(row[c])
                )
            ),
            "none",
        ),
        axis=1,
    )
    print(f"--- {name}\n{floor.unstack('k').reindex(METHODS).to_string()}")
