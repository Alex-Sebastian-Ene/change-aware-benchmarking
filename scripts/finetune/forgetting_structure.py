"""Low-rank structure of forgetting and forecasts from seed questions (cabench.forgetting).

    python scripts/finetune/forgetting_structure.py --out results/forgetting \
        --efficbench data/processed/efficbench_mmlu \
        --efficbench-parents data/processed/efficbench_mmlu_parents \
        --lineage scripts/irt/efficbench_lineage.csv \
        --testbed /scratch/$USER/testbed/confidence/answers.parquet \
        --excluded /scratch/$USER/testbed/package/excluded.csv \
        --ours /scratch/$USER/evals/confidence/answers.parquet

Families of models made from one base, each a forgetting matrix over the questions the
base answered right:
- public: the efficbench MMLU fine-tunes of one parent (lineage `fine-tuned` links, keeping
  one of any siblings that agree on 99% of answers), when a parent has --min-models; flips
  only, since only the picked answers are stored. Held out by author.
- testbed: the ablated copies of each test-bed base, per set, without the questions in
  --excluded (those chose the targeted units). Held out by ladder (a recipe's doses).
  Three signals: flips; drops in log p(right option) (`logp`, the analogue of Jin and
  Ren's loss increase); and drops in the log-odds of the right option over the best wrong
  one (`margin`). A question flips when its margin drop exceeds the base's margin, so
  `margin` is forecast as the drop minus the base's margin.
- ours: our fine-tunes' checkpoints of each base, per set, exam format; held out by run.
- ours from testbed: our checkpoints forecast from the test bed's ablations of the same
  base, on the questions both bases answered right.
Every source is optional. Writes into --out: families.csv, low_rank.csv (variance
explained), forecast.csv (mean F1 and average precision per family, signal, seed count and
method) and forecast_models.csv (the same per held-out model).
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cabench.forgetting import forecast, variance_explained

P_FLOOR = 1e-6  # floor on p(right option) before taking logs


def family(source: str, base: str, set_name: str, models, groups, signals: dict, flips,
           base_margin=None, train=None) -> dict:
    """A family of models made from one base. `train`, for a family forecast from other
    models, is (their signals, their flips)."""
    return {"source": source, "base": base, "set": set_name, "models": list(models),
            "groups": list(groups), "signals": signals, "flips": flips,
            "base_margin": base_margin, "train": train}


def public_families(responses: Path, parents: Path | None, lineage: Path, min_models: int):
    Y = np.load(responses / "responses.npy")
    names = pd.read_csv(responses / "models.csv").model_id.to_numpy()
    if parents is not None:
        Y = np.vstack([Y, np.load(parents / "responses.npy")])
        names = np.r_[names, pd.read_csv(parents / "models.csv").model_id.to_numpy()]
    index = {n: i for i, n in enumerate(names)}
    links = pd.read_csv(lineage)
    links = links[(links["use"] == "fine-tuned") & links.child.isin(index)
                  & links.parent.isin(index)]
    for parent, kids in links.groupby("parent", sort=False):
        kept = []
        for child in kids.child:
            if all((Y[index[child]] == Y[index[k]]).mean() < 0.99 for k in kept):
                kept.append(child)
        if len(kept) < min_models:
            continue
        right = Y[index[parent]] == 1
        correct = Y[[index[k] for k in kept]][:, right]
        yield family("public", parent, "mmlu", kept, [k.split("/")[0] for k in kept],
                     {"flip": 1.0 - correct}, correct == 0)


def load_answers(path: Path) -> dict[str, tuple]:
    """Per set: (model names, question ids, correct, log p(right), log-odds of the right
    option over the best wrong one), exam format only."""
    table = pq.read_table(path, columns=["model", "set", "format", "question_id", "correct",
                                         "p_answer", "p_max", "margin"],
                          filters=[("format", "=", "exam")],
                          read_dictionary=["model", "set", "format", "question_id"])
    df = table.to_pandas()
    del table
    out = {}
    for name, sub in df.groupby("set", observed=True):
        m = sub.model.cat.remove_unused_categories()
        q = sub.question_id.cat.remove_unused_categories()
        shape = (len(m.cat.categories), len(q.cat.categories))
        correct, logp, logodds = (np.full(shape, np.nan, dtype=np.float32) for _ in range(3))
        right = sub.correct.to_numpy()
        p_right = np.maximum(sub.p_answer.to_numpy(), P_FLOOR)
        # The best wrong option: the runner-up when the pick is right, else the pick.
        p_wrong = np.where(right, sub.p_answer.to_numpy() - sub.margin.to_numpy(),
                           sub.p_max.to_numpy())
        correct[m.cat.codes, q.cat.codes] = right
        logp[m.cat.codes, q.cat.codes] = np.log(p_right)
        logodds[m.cat.codes, q.cat.codes] = np.log(p_right) - np.log(np.maximum(p_wrong,
                                                                                P_FLOOR))
        out[str(name)] = (np.asarray(m.cat.categories), np.asarray(q.cat.categories, dtype=str),
                          correct, logp, logodds)
    return out


def row_of(names, name: str) -> int:
    return int(np.flatnonzero(names == name)[0])


def rows_of(names, base: str, keep=lambda n: True) -> np.ndarray:
    """The models made from `base`, by name (`<base without -base>-...`), that `keep`."""
    prefix = base.removesuffix("-base") + "-"
    return np.array([i for i, n in enumerate(names)
                     if n != base and n.startswith(prefix) and keep(n)], dtype=int)


def signals(correct, logp, logodds, b: int, rows, cols) -> tuple[dict, np.ndarray, np.ndarray]:
    """The forgetting of `rows` against the base row `b`, on the columns `cols`: each signal
    (flip, logp, margin), the flips, and the base's margins."""
    c = correct[rows][:, cols]
    base_margin = logodds[b, cols]
    return ({"flip": 1.0 - c, "logp": logp[b, cols] - logp[rows][:, cols],
             "margin": base_margin - logodds[rows][:, cols]}, c == 0, base_margin)


def answer_families(source: str, sets: dict, keep, group_of, min_models: int,
                    excluded: dict):
    for set_name, (names, qids, correct, logp, logodds) in sets.items():
        for base in (n for n in names if n.endswith("-base")):
            b, rows = row_of(names, base), rows_of(names, base, keep)
            if len(rows) < min_models:
                continue
            cols = ((correct[b] == 1) & ~np.isnan(correct[rows]).any(0)
                    & ~np.isin(qids, list(excluded.get(set_name, ()))))
            yield family(source, base, set_name, names[rows],
                         [group_of(n) for n in names[rows]],
                         *signals(correct, logp, logodds, b, rows, cols))


def cross_families(train_sets: dict, test_sets: dict, keep_test, excluded: dict):
    """Test rows forecast from all the train rows of the same base, on questions both bases
    got right."""
    for set_name in sorted(set(train_sets) & set(test_sets)):
        tr_names, tr_q, tr_c, tr_lp, tr_lo = train_sets[set_name]
        te_names, te_q, te_c, te_lp, te_lo = test_sets[set_name]
        shared = np.intersect1d(tr_q, te_q)
        shared = shared[~np.isin(shared, list(excluded.get(set_name, ())))]
        tr_i = pd.Index(tr_q).get_indexer(shared)
        te_i = pd.Index(te_q).get_indexer(shared)
        for base in sorted(n for n in set(tr_names) & set(te_names) if n.endswith("-base")):
            tb, eb = row_of(tr_names, base), row_of(te_names, base)
            tr_rows, te_rows = rows_of(tr_names, base), rows_of(te_names, base, keep_test)
            if len(tr_rows) < 2 or len(te_rows) == 0:
                continue
            ok = ((tr_c[tb, tr_i] == 1) & (te_c[eb, te_i] == 1)
                  & ~np.isnan(tr_c[tr_rows][:, tr_i]).any(0)
                  & ~np.isnan(te_c[te_rows][:, te_i]).any(0))
            train, train_flips, _ = signals(tr_c, tr_lp, tr_lo, tb, tr_rows, tr_i[ok])
            test, flips, base_margin = signals(te_c, te_lp, te_lo, eb, te_rows, te_i[ok])
            models = te_names[te_rows]
            yield family("ours from testbed", base, set_name, models, models, test, flips,
                         base_margin, train=(train, train_flips))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--efficbench", type=Path)
    p.add_argument("--efficbench-parents", type=Path)
    p.add_argument("--lineage", type=Path)
    p.add_argument("--testbed", type=Path, help="confidence.py answers over the test bed")
    p.add_argument("--excluded", type=Path, help="the test bed's excluded.csv")
    p.add_argument("--ours", type=Path, help="confidence.py answers over our evaluations")
    p.add_argument("--min-models", type=int, default=8)
    p.add_argument("--ranks", default="1,2,3,4,5")
    p.add_argument("--rank", type=int, default=3, help="factors the forecaster uses")
    p.add_argument("--seeds", default="10,30,100", help="seed question counts")
    p.add_argument("--draws", type=int, default=10, help="seed draws per held-out model")
    p.add_argument("--holdout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ranks = tuple(int(x) for x in a.ranks.split(","))
    seed_sizes = tuple(int(x) for x in a.seeds.split(","))

    excluded = {}
    if a.excluded:
        ex = pd.read_csv(a.excluded, dtype={"question_id": str})
        excluded = {s: set(q) for s, q in ex.groupby("set").question_id}
    families = []
    if a.efficbench:
        families += list(public_families(a.efficbench, a.efficbench_parents, a.lineage,
                                         a.min_models))
    testbed = load_answers(a.testbed) if a.testbed else None
    ours = load_answers(a.ours) if a.ours else None
    step = re.compile(r"-step\d+$")
    if testbed:
        families += list(answer_families("testbed", testbed, lambda n: True,
                                         lambda n: re.sub(r"-\d+$", "", n), a.min_models,
                                         excluded))
    if ours:
        families += list(answer_families("ours", ours, lambda n: bool(step.search(n)),
                                         lambda n: step.sub("", n), a.min_models, {}))
    if testbed and ours:
        families += list(cross_families(testbed, ours, lambda n: bool(step.search(n)),
                                        excluded))
    if not families:
        raise SystemExit("no family has enough models; give --efficbench, --testbed or --ours")

    a.out.mkdir(parents=True, exist_ok=True)
    described, low, summary, per_model = [], [], [], []
    for i, fam in enumerate(families):
        key = {"source": fam["source"], "base": fam["base"], "set": fam["set"]}
        flips, margin, train = fam["flips"], fam["base_margin"], fam["train"]
        described.append({**key, "models": len(fam["models"]),
                          "groups": len(set(fam["groups"])),
                          "train_models": None if train is None else len(train[1]),
                          "questions": flips.shape[1], "flip_rate": round(float(flips.mean()), 4)})
        doubt = None if margin is None else -margin
        for signal, F in fam["signals"].items():
            t0 = time.time()
            # A question flips when its margin drop exceeds the base's margin.
            less = margin if signal == "margin" else 0.0
            if train is None:
                ve = variance_explained(F, ranks, a.holdout, rng=a.seed)
                low += [{**key, "signal": signal, **r} for r in ve.to_dict("records")]
                res = forecast(F - less, flips, fam["groups"], seed_sizes, a.draws, a.rank,
                               rng=a.seed, base_doubt=doubt)
            else:
                res = forecast(train[0][signal] - less, train[1], seed_sizes=seed_sizes,
                               draws=a.draws, rank=a.rank, rng=a.seed, test=(F - less, flips),
                               base_doubt=doubt)
            if res.empty:
                print(f"{fam['source']} {fam['base']} {fam['set']}: one group, no forecast",
                      flush=True)
                continue
            res["model"] = np.asarray(fam["models"])[res.row]
            by_model = (res.groupby(["model", "seeds", "method"])[["f1", "average_precision"]]
                        .mean().reset_index())
            per_model += [{**key, "signal": signal, **r} for r in by_model.to_dict("records")]
            means = by_model.groupby(["seeds", "method"]).agg(
                models=("model", "size"), f1=("f1", "mean"),
                average_precision=("average_precision", "mean")).reset_index()
            summary += [{**key, "signal": signal, **r} for r in means.to_dict("records")]
            print(f"[{i + 1}/{len(families)}] {fam['source']} {fam['base']} {fam['set']} "
                  f"{signal}: {flips.shape[0]} models x {flips.shape[1]} questions, "
                  f"{time.time() - t0:.0f} s", flush=True)

    pd.DataFrame(described).to_csv(a.out / "families.csv", index=False)
    pd.DataFrame(low).round(4).to_csv(a.out / "low_rank.csv", index=False)
    pd.DataFrame(summary).round(4).to_csv(a.out / "forecast.csv", index=False)
    pd.DataFrame(per_model).round(4).to_csv(a.out / "forecast_models.csv", index=False)
    print(json.dumps({"families": len(families), "out": str(a.out)}))


if __name__ == "__main__":
    main()
