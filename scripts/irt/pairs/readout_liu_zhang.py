"""Read-out of run_liu_zhang.py: the Liu allocation, the Zhang baselines and the MDAD.

Rules: k = 100, t over fold means against random + paired, under-coverage fails, delta = 1.
Loads `results/irt/pairs/efficbench_mmlu_<mode>_flips/` (run_flip_strata.py), `..._flips2/`
(Liu) and `..._zhang_v3/` (Zhang), both from run_liu_zhang.py, and `..._intervals/` for the
check that the uniform rows match. Prints to stdout. `_zhang_v3/` has the ridge's interval from
the model-weighted pool; `_zhang/` and `_zhang_v2/` have the per-model-mean and per-row ones.

- `liu`: Liu allocation against run_flip_strata.py's, with the realised design effects.
- `zhang`: the Zhang ridge and AIPW variants against random + paired and the corrected estimate.
- `mdad`: the minimum detectable absolute difference per method and k.

    uv run --group irt python scripts/irt/pairs/readout_liu_zhang.py <mode> liu|zhang|mdad

with <mode> one of extended, ownruns, testbed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from judging import PAIR  # noqa: E402
from locations import PAIRS as P  # noqa: E402

MODE, PART = sys.argv[1], sys.argv[2]
K, DELTA = 100, 0.01
UP, UC = "random + paired", "random + corrected parent model"
PS, CS, G, LIU = (
    "random + paired, flip strata",
    "random + corrected, flip strata",
    ", shared guard",
    ", Liu allocation",
)
X = " (cross-lineage map)" if MODE == "extended" else ""
RIDGE = "random + ridge (Zhang)"
AIPW, AIPW_X = "random + AIPW (Zhang)", "random + AIPW (Zhang), cross-fitted"
AIPW_P, AIPW_PX = "random + AIPW (Zhang) + parent", "random + AIPW (Zhang) + parent, cross-fitted"
LIU_METHODS = [
    UP,
    PS + X,
    PS + G + X,
    PS + LIU + X,
    PS + LIU + G + X,
    UC,
    CS + X,
    CS + G + X,
    CS + LIU + X,
    CS + LIU + G + X,
]
ZHANG_METHODS = [UP, UC, RIDGE, AIPW, AIPW_X, AIPW_P, AIPW_PX]
COLS = ["pred_score", "low_80", "high_80", "low_95", "high_95"]
KEYS = ["split", "model_id", "parent", "method", "k", "seed"]
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 72)

use = [*KEYS, "kind", "true_score", *COLS, "signed_error", "abs_error"]
frames = {}
FOLDER = {"flips": "flips", "flips2": "flips2", "zhang": "zhang_v3"}
for tag, folder in FOLDER.items():
    keep = use + (["var_noguard", "deff_true", "map"] if tag != "zhang" else [])
    frames[tag] = pd.read_csv(
        P / f"efficbench_mmlu_{MODE}_{folder}/predictions.csv",
        low_memory=False,
        usecols=lambda c, keep=keep: c in keep,
    )
old = pd.read_csv(
    P / f"efficbench_mmlu_{MODE}_intervals/predictions.csv", low_memory=False, usecols=KEYS + COLS
)
b = old[old.method.isin([UP, UC])].set_index(KEYS)[COLS].sort_index()
for tag in ("flips2", "zhang"):
    a = frames[tag][frames[tag].method.isin([UP, UC])].set_index(KEYS)[COLS].sort_index()
    same = a.index.equals(b.index)
    print(
        f"check: uniform paired and corrected in _{FOLDER[tag]} vs _intervals: same rows {same}, "
        "largest difference "
        f"{np.nanmax(np.abs(a.to_numpy() - b.to_numpy())) if same else float('nan'):.1e}"
    )
# uniform rows from the same run (same IRT fit) as the new methods
uniform = frames["zhang" if PART == "zhang" else "flips2"]
uniform = uniform[uniform.method.isin([UP, UC])]
r = pd.concat([*(f[~f.method.isin([UP, UC])] for f in frames.values()), uniform], ignore_index=True)
for meth in (UP, UC):
    x = uniform[uniform.method == meth].set_index(KEYS)[COLS].sort_index()
    y = b.loc[b.index.get_level_values("method") == meth].reindex(x.index)
    dd = np.abs(x.to_numpy() - y.to_numpy())
    print(
        f"  {meth}: largest {np.nanmax(dd):.1e}, median {np.nanmedian(dd):.1e}, rows exact "
        f"{(dd.max(1) == 0).mean():.3f}"
    )
label = r[r.method == PS + X].groupby(PAIR).map.first().rename("map_label")
r = r.merge(label.reset_index(), on=PAIR, how="left")
r["mapped"] = r.map_label.fillna("uniform fallback") != "uniform fallback"
judging.add_intervals(r)
r["band"] = judging.band(r.true_score)
r["hit"] = judging.detected(r.true_score, r.low_95, r.high_95, DELTA)
r["hit0"] = judging.detected(r.true_score, r.low_95, r.high_95, 0)
print(f"##### {MODE}, {PART}: {r.groupby(PAIR).ngroups} pairs")

METHODS = {"liu": LIU_METHODS, "zhang": ZHANG_METHODS}.get(
    PART, list(dict.fromkeys(LIU_METHODS + ZHANG_METHODS))
)
r = r[r.method.isin(METHODS)].reset_index(drop=True)
if PART == "liu":
    ownruns = {
        "own fine-tune, mapped (1.5B, 7B)": (r.kind == "own fine-tune") & r.mapped,
        "twin, mapped": (r.kind == "twin") & r.mapped,
    }
else:
    ownruns = {
        "own fine-tune (30)": "own fine-tune",
        "twin (4)": "twin",
        "efficbench fine-tuned": "fine-tuned",
    }
efficbench = None if PART == "liu" else "efficbench fine-tuned"
subsets = judging.subsets(MODE, r.kind, ownruns, efficbench=efficbench)


def mdad(sub, hit, min_pairs=3):
    """Yauney et al. convention: per method, k, seed, detection share in 0.5-point bands of
    |true change|; the centre of the lowest band with >= 80%, averaged over the seeds where one
    exists."""
    s = sub.assign(b=np.floor(sub.true_score.abs() * 100 / 0.5).astype(int))
    size = s.drop_duplicates(PAIR).groupby("b").size()
    s = s[s.b.isin(size[size >= min_pairs].index)]
    share = s.groupby(["method", "k", "seed", "b"])[hit].mean()
    ok = share[share >= 0.8].reset_index()
    lowest = ok.groupby(["method", "k", "seed"]).b.min()
    seeds = s.groupby(["method", "k"]).seed.nunique()
    centre = (lowest + 0.5) * 0.5
    mean = centre.groupby(["method", "k"]).mean()
    found = lowest.groupby(["method", "k"]).size().reindex(seeds.index).fillna(0) / seeds
    cell = mean.reindex(seeds.index).map(lambda v: f"{v:.2f}" if pd.notna(v) else "none") + (
        1 - found
    ).map(lambda v: "" if v == 0 else f" ({v:.0%} none)")
    return cell.unstack("k").reindex(METHODS)


if PART in ("liu", "zhang"):
    print(f"\n=== bias, coverage, median width at k={K} (points)")
    for name, mask in subsets.items():
        print(f"--- {name}\n{judging.bias_table(r[mask & (r.k == K)], METHODS).to_string()}")

    second = {m: (m.replace(LIU, "") if LIU in m else UC) for m in METHODS}
    what = (
        "the same estimator with the flip-strata allocation"
        if PART == "liu"
        else "uniform corrected"
    )
    for unit, text in judging.win_units(r, MODE):
        print(f"\n=== win rule vs {UP} at k={K}, {text} (points); in brackets: vs {what}")
        for name, mask in subsets.items():
            sub = r[mask & (r.k == K)]
            print(f"--- {name}")
            for method in METHODS[1:]:
                m, lo, hi, n = judging.t_interval(sub, method, UP, unit)
                extra = ""
                if (PART == "liu" and LIU in method) or (
                    PART == "zhang" and method not in (UP, UC)
                ):
                    m2, lo2, hi2, _ = judging.t_interval(sub, method, second[method], unit)
                    extra = f"   [{m2 * 100:+.2f} ({lo2 * 100:+.2f}, {hi2 * 100:+.2f})]"
                print(
                    f"  {method:66s} {m * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}] units "
                    f"{n:3d} {judging.verdict(lo, hi, n)}{extra}"
                )

    print(
        f"\n=== false alarms at k={K}: |true| <= delta and the 95% interval entirely outside "
        "+/-delta"
    )
    judging.print_false_alarms(
        judging.null_rows(r[r.k == K], DELTA),
        subsets,
        METHODS,
        "  {method:66s} alarms {alarms:4d}/{rows:5d} ({rate:.4f}); pairs {flagged}",
        skip_empty=False,
    )

    if PART == "liu":
        print(
            "\n=== design effect against uniform at the same k (median over pairs): realised with "
            "each guard; "
            "like for like without guards; expected from the true D"
        )
        r["width_noguard"] = judging.width_noguard(r, MODE, [UP, UC])
        wmean = r.groupby(["method", "k", *PAIR])[["width_95", "width_noguard"]].mean()
        rows = []
        for name, mask in subsets.items():
            idx = pd.MultiIndex.from_frame(r[mask].drop_duplicates(PAIR)[PAIR])
            for method in METHODS:
                if method in (UP, UC):
                    continue
                own = UP if method.startswith("random + paired") else UC
                for k in sorted(r.k.unique()):
                    num, den = wmean.loc[(method, k)].reindex(idx), wmean.loc[(own, k)].reindex(idx)
                    dt = r[mask & (r.method == method) & (r.k == k)].groupby(PAIR).deff_true.first()
                    rows.append(
                        {
                            "subset": name,
                            "method": method,
                            "k": k,
                            "realised": ((num.width_95 / den.width_95) ** 2).median(),
                            "like for like": ((num.width_noguard / den.width_noguard) ** 2)
                            .replace(np.inf, np.nan)
                            .median(),
                            "expected": dt.median(),
                        }
                    )
        d = pd.DataFrame(rows)
        for col in ("realised", "like for like", "expected"):
            print(f"--- {col}")
            print(
                d.pivot_table(index=["subset", "method"], columns="k", values=col)
                .round(3)
                .to_string()
            )

    print(
        "\n=== detection by true-change band (% of rows whose 95% interval clears +/-delta on the "
        "true side)"
    )
    judging.print_detection(r, subsets, METHODS)

print(
    "\n=== MDAD (Yauney et al. convention): centre of the lowest 0.5-point band of |true change| "
    "with >= 80% "
    "detection, mean over seeds (bands with < 3 pairs skipped)"
)
for hit, text in (
    ("hit", "detection = 95% interval clears +/-delta (delta = 1) on the true side"),
    ("hit0", "detection = 95% interval excludes zero on the true side (delta = 0)"),
):
    print(f"##### {text}")
    for name, mask in subsets.items():
        sub = r[mask]
        if sub.empty:
            continue
        print(f"--- {name}\n{mdad(sub, hit).to_string()}")
