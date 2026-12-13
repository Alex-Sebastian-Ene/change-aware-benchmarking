"""Read-out of the interval runs: k = 100, t over fold means, under-coverage fails, delta = 1 point.

Reads `results/irt/pairs/efficbench_mmlu_<mode>_intervals/` (from run_intervals.py) and, to check
that the five existing methods are unchanged, `efficbench_mmlu_<mode>/` (from efficbench_pairs.py
or run_own_pairs.py). Prints to stdout.

    uv run --group irt python scripts/irt/pairs/readout_intervals.py extended|ownruns|testbed
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judging  # noqa: E402
from locations import PAIRS  # noqa: E402

MODE = sys.argv[1]
OUT, OLD = PAIRS / f"efficbench_mmlu_{MODE}_intervals", PAIRS / f"efficbench_mmlu_{MODE}"
K, DELTA, PAIRED = 100, 0.01, "random + paired"
OLD_METHODS = [
    PAIRED,
    "random + IRT score gap",
    "V-optimal + IRT score gap",
    "random + parent model",
    "random + corrected parent model",
]
pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_colwidth", 60)

records = pd.read_csv(OUT / "predictions.csv", low_memory=False)
pairs = pd.read_csv(OUT / "pairs.csv")
at = records[records.k == K].copy()
judging.add_intervals(at)
methods = OLD_METHODS + sorted(set(at.method) - set(OLD_METHODS))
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
    extended={"fine-tuned": "fine-tuned", "version step": "version step", "all": every},
    efficbench="fine-tuned (efficbench)",
)

print(f"##### {MODE}: {pairs.shape[0]} pairs; kinds {pairs.kind.value_counts().to_dict()}")

# reproducibility of the existing five methods against the earlier run
old = pd.read_csv(OLD / "summary.csv")
both = old.merge(
    pd.read_csv(OUT / "summary.csv"), on=["kind", "method", "k"], suffixes=("_old", "_new")
)
diff = max(
    (both[f"{c}_old"] - both[f"{c}_new"]).abs().max()
    for c in ("signed_error", "abs_error", "coverage_95")
)
print(
    f"existing five methods vs {OLD.name}: {both.method.nunique()} methods matched, "
    f"largest difference in signed/abs error or coverage95 = {diff:.2e}"
)

print(f"\n=== bias, coverage and median width at k={K} (points)")
for name, mask in subsets.items():
    print(f"--- {name}")
    t = judging.bias_table(at[mask], methods, "fails (under-cov)", (80, 95), estimated=True)
    print(t.to_string())

print(
    f"\n=== win rule vs {PAIRED}: t-interval over fold means of the abs-error difference, k={K} "
    "(points)"
)
for name, mask in subsets.items():
    print(f"--- {name}")
    for method in methods[1:]:
        m, lo, hi, n = judging.t_interval(at[mask], method, PAIRED, by=judging.PAIR)
        print(
            f"  {method:33s} {m * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}]  folds {n}  "
            f"{judging.verdict(lo, hi, n)}"
        )

print(
    f"\n=== step 6: false alarms, delta = {DELTA}, k={K}: |true| <= delta and the interval "
    "entirely outside +/-delta"
)
judging.print_false_alarms(
    judging.null_rows(at, DELTA),
    subsets,
    methods,
    "  {method:33s} alarms {alarms:5d}/{rows:5d} ({rate:.4f}); pairs with any alarm "
    "{flagged:3d} of {pairs}; 'within +/-delta' verdicts {within:.3f}",
)

pe = at[at.method == "random + paired estimates"]
print(f"\n=== paired_estimates decisions at k={K}, 95% (tie = inside +/-delta; a/b = excludes 0)")
for name, mask in subsets.items():
    d = pe[mask[pe.index]].decision_95.value_counts(normalize=True).round(3).to_dict()
    print(f"  {name:28s} {d}")

print(
    "\n=== +1 pseudo-flip (random + paired) vs quarter pseudo-draw (paired estimates): coverage95 "
    "and mean width by kind"
)
widths = at[at.method.isin([PAIRED, "random + paired estimates"])]
cov = widths.groupby(["method", "kind"])[["cov_95", "width_95"]].mean()
print(cov.assign(width_95=lambda d: d.width_95 * 100).round(3).to_string())

print(f"\n=== lineage bias at k={K}: mean signed error (points) per method")
fine = at[at.kind == "fine-tuned"]
llama = fine[fine.parent.str.startswith(("meta-llama/Llama-2", "huggingface/llama"))]
groups = {
    "efficbench Llama-2/LLaMA children": llama,
    "  of which |true| <= delta": llama[llama.true_score.abs() <= DELTA],
    "efficbench other children": fine[~fine.index.isin(llama.index)],
}
if MODE != "extended":
    ours = at[~at.kind.isin(["fine-tuned", "version step"])]
    seven = ours.model_id.str.contains("qwen2.5-7b") & (ours.parent.str.contains("qwen2.5-7b"))
    groups |= {"Qwen2.5-7B family (ours)": ours[seven], "other bases (ours)": ours[~seven]}
    if MODE == "testbed":
        groups["Qwen2.5-7B stage 1"] = ours[seven & (ours.kind == "stage 1")]
bias = pd.DataFrame({n: g.groupby("method").signed_error.mean() * 100 for n, g in groups.items()})
print("pairs:", {n: g.groupby(judging.PAIR).ngroups for n, g in groups.items()})
print(bias.reindex(methods).round(2).to_string())
named = [
    "elyza/ELYZA-japanese-Llama-2-13b-instruct",
    "wei123602/llama2-13b-FINETUNE3_TEST",
    "CHIH-HUNG/llama-2-13b-FINETUNE5_4w-r4-q_k_v_o",
    "ausboss/llama7b-wizardlm-unfiltered",
]
print("--- the four earlier V-optimal false-alarm pairs: true change and mean estimate (points)")
t = (
    at[at.model_id.isin(named)]
    .groupby(["model_id", "method"])
    .agg(true=("true_score", "first"), est=("pred_score", "mean"))
)
print(
    (t.unstack("method").est.reindex(columns=methods) * 100)
    .round(2)
    .assign(true=(t.true.groupby("model_id").first() * 100).round(2))
    .to_string()
)
