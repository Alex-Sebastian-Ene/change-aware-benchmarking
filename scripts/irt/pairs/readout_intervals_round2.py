"""Read-out of run_intervals_round2.py's methods against run_intervals.py's, same rules.

Reads `results/irt/pairs/efficbench_mmlu_<mode>_intervals/` and `..._intervals2/` (from
run_intervals.py and run_intervals_round2.py), and, when present,
`..._intervals2_saved/new_methods.csv` (from `run_intervals_round2.py <mode> --saved`). Prints
to stdout.

    uv run --group irt python scripts/irt/pairs/readout_intervals_round2.py <mode> [saved]

with <mode> one of extended, ownruns, testbed.

saved: run_intervals.py's predictions plus the --saved post-processing.
Otherwise reads *_intervals2 and checks it against *_intervals and, when the file is there,
against the saved version. The logged run's folders also hold `MBAT, per-root regression`,
which equals `MBAT, no regression` on every row (decision log, 5 Dec); it is left out here.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import PAIRS, run_folder  # noqa: E402

MODE = sys.argv[1]
FROM_SAVED = len(sys.argv) > 2 and sys.argv[2] == "saved"
SAVED = run_folder(MODE, "_intervals2_saved") / "new_methods.csv"
OLD, NEW = PAIRS / f"efficbench_mmlu_{MODE}_intervals", PAIRS / f"efficbench_mmlu_{MODE}_intervals2"
K, DELTA, PAIRED = 100, 0.01, "random + paired"
NEW_METHODS = [
    "V-optimal + drift 25 by kind",
    "MBAT, within-kind regression",
]
SHOW = [
    PAIRED,
    "V-optimal + IRT score gap",
    "MBAT",
    "MBAT, no regression",
    "MBAT, within-kind regression",
    "V-optimal + drift 25",
    "V-optimal + drift 25 by kind",
]
COLS = ["pred_score", "low_80", "high_80", "low_95", "high_95"]
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)

old = pd.read_csv(OLD / "predictions.csv", low_memory=False)
saved = pd.read_csv(SAVED, low_memory=False) if FROM_SAVED or SAVED.exists() else None
if FROM_SAVED:
    records = pd.concat([old, saved[saved.method.isin(NEW_METHODS)]], ignore_index=True)
    print(f"##### {MODE} (SAVED-MODE DRAFT: run_intervals + post-processing)")
else:
    records = pd.read_csv(NEW / "predictions.csv", low_memory=False)
    print(f"##### {MODE}: {NEW.name}")
    keys = ["split", "model_id", "parent", "method", "k", "seed"]
    a = records[records.method.isin(old.method.unique())].set_index(keys).sort_index()
    b = old.set_index(keys).sort_index()
    same_rows = a.index.equals(b.index)
    diff = np.nanmax(np.abs(a[COLS].to_numpy() - b[COLS].to_numpy())) if same_rows else np.nan
    nan_same = same_rows and (a[COLS].isna().to_numpy() == b[COLS].isna().to_numpy()).all()
    print(
        f"run_intervals methods ({old.method.nunique()}): same rows {same_rows}, largest "
        f"difference in estimate or interval {diff:.2e}, same NaN pattern {nan_same}"
    )
    s_old, s_new = pd.read_csv(OLD / "summary.csv"), pd.read_csv(NEW / "summary.csv")
    both = s_old.merge(s_new, on=["kind", "method", "k"], suffixes=("_old", "_new"))
    worst = max(
        (both[f"{c}_old"] - both[f"{c}_new"]).abs().max()
        for c in ("signed_error", "abs_error", "coverage_80", "coverage_95", "width_95")
    )
    print(f"summary.csv: {both.method.nunique()} methods matched, largest difference {worst:.2e}")
    if saved is None:
        print(f"new methods vs --saved post-processing: skipped ({SAVED} not found)")
    else:
        c = records[records.method.isin(NEW_METHODS)].set_index(keys).sort_index()
        d = saved[saved.method.isin(NEW_METHODS)].set_index(keys).sort_index()
        print(
            f"new methods vs --saved post-processing: same rows {c.index.equals(d.index)}, largest "
            f"difference {np.nanmax(np.abs(c[COLS].to_numpy() - d[COLS].to_numpy())):.2e}"
        )

pairs = pd.read_csv(OLD / "pairs.csv")
records = records.merge(
    pairs[["child", "parent", "evidence"]].rename(columns={"child": "model_id"}),
    on=["model_id", "parent"],
    how="left",
)
at = records[records.k == K].copy()
judging.add_intervals(at)
every = at.kind.notna()
subsets = judging.subsets(
    MODE,
    at.kind,
    ownruns={
        "own fine-tune": "own fine-tune",
        "twin": "twin",
        "fine-tuned (efficbench)": "fine-tuned",
        "all": every,
    },
    extended={"fine-tuned": "fine-tuned", "all": every},
    efficbench="fine-tuned (efficbench)",
)

print("\n=== qualifying drift groups and MBAT fallbacks at k=100")
for method in ("V-optimal + drift 25", "V-optimal + drift 25 by kind"):
    d = at[(at.method == method) & at.pred_score.notna()]
    keys = ["split", "root"] + (["kind"] if "by kind" in method else [])
    sizes = d.groupby(keys).apply(lambda g: g.groupby(["model_id", "parent"]).ngroups)
    print(
        f"  {method:30s} groups {len(sizes):3d}, pairs {int(sizes.sum()):4d}; by kind "
        f"{d.groupby('kind').apply(lambda g: g.groupby(['model_id', 'parent']).ngroups).to_dict()}"
    )
for method in NEW_METHODS[1:]:
    fb = at[at.method == method].groupby(["model_id", "parent", "kind"]).fallback.first()
    fb = fb.astype(bool)
    print(
        f"  {method:30s} fallback {int(fb.sum())} of {len(fb)} pairs; by kind "
        f"{fb.groupby('kind').agg(['sum', 'size']).apply(tuple, axis=1).to_dict()}"
    )

print(f"\n=== bias, coverage, median width at k={K} (points)")
for name, mask in subsets.items():
    print(f"--- {name}\n{judging.bias_table(at[mask], SHOW, estimated=True).to_string()}")

units = [("split", "fold means (logged rule)")]
if MODE == "testbed":
    units.append(("evidence", "chain means (supplementary; chains share their fold's item fit)"))
for unit, label in units:
    print(f"\n=== win rule vs {PAIRED}, {label}, k={K} (points)")
    for name, mask in subsets.items():
        if unit == "evidence" and not name.startswith(("stage", "all stages")):
            continue
        print(f"--- {name}")
        for method in SHOW[1:]:
            m, lo, hi, n = judging.t_interval(at[mask], method, PAIRED, unit)
            print(
                f"  {method:31s} {m * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}]  units "
                f"{n:3d}  {judging.verdict(lo, hi, n)}"
            )

print(f"\n=== step 6: false alarms, delta = {DELTA}, k={K}")
null = judging.null_rows(at, DELTA)
judging.print_false_alarms(
    null,
    subsets,
    SHOW,
    "  {method:31s} alarms {alarms:5d}/{rows:5d} ({rate:.4f}); pairs with any alarm "
    "{flagged:3d} of {pairs}",
)

if MODE == "testbed":
    print(
        f"\n=== test bed by base and stage, k={K}: signed (points), cov95, median width95 (points)"
    )
    st = at[at.kind.str.startswith("stage") & at.method.isin(SHOW)]
    g = st.groupby(["method", "parent", "kind"])
    t = pd.DataFrame(
        {
            "signed": g.signed_error.mean() * 100,
            "cov95": g.cov_95.mean(),
            "w95": g.width_95.median() * 100,
        }
    )
    for col in t:
        print(f"--- {col}\n{t[col].unstack(['parent', 'kind']).reindex(SHOW).round(3).to_string()}")
    s1 = null[null.kind == "stage 1"]
    print("--- stage-1 false alarms by base (rate, pairs with any)")
    for method in SHOW:
        g = s1[s1.method == method]
        r = g.groupby("parent").alarm.mean().round(3).to_dict()
        p = g.groupby(["parent", "model_id"]).alarm.any().groupby("parent").sum().to_dict()
        print(f"  {method:31s} {r} {p}")

print(f"\n=== lineage bias at k={K}: mean signed error (points)")
fine = at[at.kind == "fine-tuned"]
llama = fine[fine.parent.str.startswith(("meta-llama/Llama-2", "huggingface/llama"))]
groups = {
    "Llama-2/LLaMA children": llama,
    "  null (|true| <= delta)": llama[llama.true_score.abs() <= DELTA],
}
if MODE != "extended":
    ours = at[~at.kind.isin(["fine-tuned", "version step"])]
    seven = ours.model_id.str.contains("qwen2.5-7b") & ours.parent.str.contains("qwen2.5-7b")
    groups |= {"Qwen2.5-7B family (ours)": ours[seven], "other bases (ours)": ours[~seven]}
bias = pd.DataFrame({n: g.groupby("method").signed_error.mean() * 100 for n, g in groups.items()})
print("pairs:", {n: g.groupby(["model_id", "parent"]).ngroups for n, g in groups.items()})
print(bias.reindex(SHOW).round(2).to_string())
