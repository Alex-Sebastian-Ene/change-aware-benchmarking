"""Our fine-tunes, or the ablation test bed, in the efficbench MMLU pair protocol.

Reuses efficbench_pairs / run_pairs unchanged: the efficbench matrix (with the downloaded
parents) is cut to the MMLU items our models answered (excluded questions dropped for every
model), our rows are appended, and our pairs are added to efficbench's with their own kinds.
The other drivers in this folder import this module for `build` (the same matrix, pairs and
roots, so the folds match), `settings` (their full and --smoke runs) and `show`.

Inputs: the efficbench matrix and downloaded parents (`efficbench_pairs.load_with_parents`),
`scripts/irt/efficbench_lineage.csv`, and either our fine-tune package (`ownruns`:
`models.csv`, `excluded.csv`, `responses_mmlu_exam.npz`, `mmlu_efficbench_items.csv`) or the
test-bed package (`testbed`: `variants.csv`, `excluded.csv`, `responses_mmlu.npz`,
`mmlu_efficbench_items.csv`); package folders as set in `locations.py`.
Writes: `results/irt/pairs/efficbench_mmlu_<mode>/` (`run_pairs.run`'s files).
Overrides: `run_pairs.fit_context` and `run_pairs.evaluate_pair` are wrapped to print timings
(results unchanged).

    uv run --group irt python scripts/irt/pairs/run_own_pairs.py ownruns
    uv run --group irt python scripts/irt/pairs/run_own_pairs.py testbed
    add --dry to stop before the run (prints pairs, groups and drops only)
"""

import sys
import time

import numpy as np
import pandas as pd
from locations import FINETUNE as OWN
from locations import TESTBED, check_mode, finetune, run_folder, testbed

MODE = check_mode(sys.argv[1])  # the drivers that import this module share its mode
DRY, SMOKE = "--dry" in sys.argv, "--smoke" in sys.argv

import efficbench_pairs as ep  # noqa: E402
import run_pairs as rp  # noqa: E402
from run_experiment import FAMILY_DIST, KS, SEEDS  # noqa: E402

from cabench.pairs import drop_near_duplicates  # noqa: E402
from cabench.splits import behaviour_families  # noqa: E402

pd.set_option("display.width", 220, "display.max_columns", 30)
SUMMARY = [
    "kind",
    "method",
    "n_pairs",
    "signed_error",
    "abs_error",
    "coverage_80",
    "coverage_95",
    "width_95",
]


def our_matrix(npz, items_map, excluded):
    """Our answers reordered to efficbench item order; efficbench items we lack are dropped."""
    z = np.load(npz, allow_pickle=False)
    column = {q: j for j, q in enumerate(z["questions"])}
    mapping = pd.read_csv(items_map)
    assert mapping.item_idx.is_unique and mapping.question_id.is_unique
    dropped = set(excluded.question_id)
    mapping = mapping[mapping.question_id.isin(column) & ~mapping.question_id.isin(dropped)]
    mapping = mapping.sort_values("item_idx")
    columns = mapping.question_id.map(column).to_numpy()
    correct = z["correct"][:, columns]
    assert (correct >= 0).all(), "missing answers on kept items"
    return correct.astype(np.float32), z["models"].astype(str), mapping


def efficbench_pairs(names):
    links = pd.read_csv(ep.LINEAGE)
    tested = links[(links["use"] != "related") & links.child.isin(names)]
    tested = tested[tested.parent.isin(names)]
    pairs = pd.DataFrame(
        {
            "child": tested.child.values,
            "parent": tested.parent.values,
            "kind": np.where(tested["use"] == "fine-tuned", rp.FOCUS, "version step"),
            "evidence": tested.evidence.values,
        }
    )
    return links, pairs


def own_pairs():
    finetune()
    models = pd.read_csv(OWN / "models.csv")
    excluded = pd.read_csv(OWN / "excluded.csv")
    excluded = excluded[(excluded["set"] == "mmlu") & (excluded["models"] == "all")]
    correct, ours, mapping = our_matrix(
        OWN / "responses_mmlu_exam.npz", OWN / "mmlu_efficbench_items.csv", excluded
    )
    models = models.set_index("model").loc[ours].reset_index()
    checkpoints = models[models.kind == "checkpoint"]
    twins = models[models.kind == "twin"]
    pairs = pd.concat(
        [
            pd.DataFrame(
                {
                    "child": checkpoints.model,
                    "parent": checkpoints.base,
                    "kind": "own fine-tune",
                    "evidence": "own run " + checkpoints.run,
                }
            ),
            pd.DataFrame(
                {
                    "child": twins.model,
                    "parent": twins.twin_of,
                    "kind": "twin",
                    "evidence": "retrained twin",
                }
            ),
        ]
    )
    print(
        f"our models: {len(ours)} ({models.kind.value_counts().to_dict()}); "
        f"excluded MMLU questions dropped: {len(excluded)}"
    )
    return correct, ours, mapping, pairs


def testbed_answers():
    """The test bed's variants.csv, its excluded MMLU questions, and its answers (our_matrix)."""
    testbed()
    variants = pd.read_csv(TESTBED / "variants.csv")
    excluded = pd.read_csv(TESTBED / "excluded.csv")
    excluded = excluded[excluded["set"] == "mmlu"]
    matrix = our_matrix(
        TESTBED / "responses_mmlu.npz", TESTBED / "mmlu_efficbench_items.csv", excluded
    )
    return variants, excluded, *matrix


def testbed_pairs():
    variants, excluded, correct, ours, mapping = testbed_answers()
    assert set(ours) == set(variants.name), "matrix and variants.csv disagree"
    base_name = variants[variants.stage == 0].set_index("base").name
    stages = variants[variants.stage > 0].copy()
    pairs = pd.DataFrame(
        {
            "child": stages.name.values,
            "parent": stages.base.map(base_name).values,
            "kind": "stage " + stages.stage.astype(str).values,
            "evidence": stages.ladder.values,
        }
    )
    print(f"test bed models: {len(ours)}; MMLU questions excluded by the package: {len(excluded)}")
    return correct, ours, mapping, pairs


def timing():
    fit, evaluate, state = (
        rp.fit_context,
        rp.evaluate_pair,
        {"t": 0.0, "n": 0, "start": time.time()},
    )

    def timed_fit(*args, **kwargs):
        start = time.time()
        ctx = fit(*args, **kwargs)
        print(f"  item fit {time.time() - start:.0f}s on {len(args[0])} models", flush=True)
        return ctx

    def timed_evaluate(*args, **kwargs):
        start = time.time()
        rows = evaluate(*args, **kwargs)
        state["t"] += time.time() - start
        state["n"] += 1
        if state["n"] % 25 == 0:
            print(
                f"  {state['n']} pairs evaluated, {state['t'] / state['n']:.1f}s each, "
                f"{(time.time() - state['start']) / 60:.1f} min elapsed",
                flush=True,
            )
        return rows

    rp.fit_context, rp.evaluate_pair = timed_fit, timed_evaluate


def build(report=False):
    """(Y, names, items, pairs, roots, item_idx) for MODE.

    The efficbench matrix with the downloaded parents and its pairs; for ownruns and testbed, cut
    to the items our models answered (item_idx, efficbench order), with our rows and pairs added.
    Roots are lineage groups. `report` prints name clashes, the matrix size, the dropped pairs
    and our pairs per lineage group.
    """
    Y, names, items, _ = ep.load_with_parents()
    item_idx, ours, our = np.arange(Y.shape[1]), [], None
    if MODE != "extended":
        correct, ours, mapping, our = own_pairs() if MODE == "ownruns" else testbed_pairs()
        if report:
            lower = {n.lower() for n in names}
            clash = [n for n in ours if n.lower() in lower]
            similar = sorted(
                n for n in names if any(s in n.lower() for s in ("qwen2.5", "qwen2_5", "smollm"))
            )
            print(
                f"our names already in efficbench: {clash or 'none'}; "
                f"efficbench names containing qwen2.5/smollm: {similar or 'none'}"
            )
        item_idx = mapping.item_idx.to_numpy()
        assert (items.iloc[item_idx].subject.to_numpy() == mapping.subject.to_numpy()).all()
        Y, items = np.vstack([Y[:, item_idx], correct]), items.iloc[item_idx]
        names = np.r_[names, ours]
        if report:
            print(
                f"matrix: {Y.shape[0]} models x {Y.shape[1]} items "
                f"({14042 - Y.shape[1]} efficbench items dropped for everyone)"
            )
    links, pairs = efficbench_pairs(names)
    if our is not None:
        pairs = pd.concat([pairs, our], ignore_index=True)
        links = pd.concat([links[["child", "parent"]], our[["child", "parent"]]])
    group = ep.lineage_groups(names, behaviour_families(Y, FAMILY_DIST), links)
    pairs["root"] = [f"group {group[c]}" for c in pairs.child]
    pairs = pairs[["child", "parent", "root", "kind", "evidence"]]
    kept = drop_near_duplicates(pairs, Y, names)
    roots = np.array([f"group {group[n]}" for n in names])
    if report:
        dropped = pairs[~pairs.child.isin(kept.child)]
        print(f"near-duplicate siblings dropped: {dropped.kind.value_counts().to_dict() or 'none'}")
        if len(dropped) and (dropped.kind != rp.FOCUS).any():
            print(dropped[dropped.kind != rp.FOCUS][["child", "parent", "kind"]].to_string())
        print(f"{len(kept)} pairs in {kept['root'].nunique()} separate lineage groups", flush=True)
        print(kept.kind.value_counts().to_string())
        ours_set = set(ours)
        for root, g in kept[kept.child.isin(ours_set)].groupby("root"):
            members = names[roots == root]
            print(
                f"  {root}: {len(g)} of our pairs; group has "
                f"{sum(m in ours_set for m in members)} of our models and "
                f"{sum(m not in ours_set for m in members)} efficbench models "
                f"{[m for m in members if m not in ours_set][:5]}"
            )
    return Y, names, items, kept, roots, item_idx


def settings(pairs, suffix):
    """(folds, ks, seeds, fit arguments, output folder) for MODE and `suffix`.

    With --smoke: the first two folds, k = 50 and 100, two seeds and 100 epochs, into
    `<folder>_smoke`.
    """
    folds = rp.make_folds(pairs)
    if SMOKE:
        return folds[:2], [50, 100], range(2), {"epochs": 100}, run_folder(MODE, suffix + "_smoke")
    return folds, KS, SEEDS, {}, run_folder(MODE, suffix)


def show(summary):
    """Print the summary's main columns at k = CHECK_K."""
    print(summary[summary.k == rp.CHECK_K][SUMMARY].to_string(), flush=True)


def main():
    if MODE not in ("ownruns", "testbed"):
        raise SystemExit(f"mode must be ownruns or testbed, not {MODE!r}")
    Y, names, items, pairs, roots, _ = build(report=True)
    folds = rp.make_folds(pairs)
    for i, fold in enumerate(folds):
        in_fold = pairs[pairs.root.isin(fold)]
        print(f"  fold {i}: {len(fold)} groups, kinds {in_fold.kind.value_counts().to_dict()}")
    if DRY:
        return
    timing()
    out = run_folder(MODE)
    summary, _, checks = rp.run(
        Y, names, pairs, roots, pd.factorize(items.subject)[0], out, rp.N_DIMS, KS, SEEDS, folds
    )
    shown = summary[(summary.kind == rp.FOCUS) & (summary.k == rp.CHECK_K)]
    print(shown[["method", "abs_error", "right_direction", "coverage_80", "coverage_95"]])
    print(checks)
    show(summary)
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
