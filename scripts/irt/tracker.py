"""Run the change tracker on a set of MMLU-Pro runs and save one row per checkpoint and target.

Every fold learns its prior and corrections from its training pairs, then follows its test runs
with k questions per checkpoint, new random ones every time. The targets are the 14 subjects and
the whole. Looking back over the finished estimates (as_live) needs no new fit, so the reports do
that from the saved rows.

Run: uv run --group irt --group matrix python scripts/irt/tracker.py <source> [option=value ...]
Sources: pro built_pro_dev built_pro_fresh team_pro ladders_pro ladders_pro_final.
Options: ks=100,200, seeds=3, name=<output>, and three that test what is needed at all:
- base=500: the base only answers 500 random questions and the panel,
- public=1: team_pro's bases are not asked, the leaderboard's published answers are used,
- irt=0: random questions and the kernel regression, with everything that is learned from past
  fine-tunes, but no IRT model.
<name>_past has the same estimates for the training pairs, each made without its own lineage.
"""

import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pro_data
from pro_data import OUT, PRO_SUBJECTS

from cabench.regression import add_regression
from cabench.sampling import audit_order, difference_change
from cabench.track import (
    LOOK_BACK,
    OVERALL,
    ask_base,
    attend,
    capability_targets,
    checkpoint_rows,
    correct_rows,
    learn_corrections,
    learn_prior_both_ways,
    questions,
    run_attention,
    run_problem,
    smooth_run,
)

THREADS = 6
RUN = ["fold", "run", "seed", "k"]
SOURCES = ("pro", "built_pro_dev", "built_pro_fresh", "team_pro", "ladders_pro",
           "ladders_pro_final")  # fmt: skip


def prepare(fold):
    """(codes, targets): every question's subject, and the question weights of every target.

    The targets are overall, the whole of MMLU-Pro (the same weights, so the whole counts twice
    when the panel is chosen) and every subject."""
    codes = pd.Categorical(fold["area"], list(PRO_SUBJECTS)).codes.astype(int)
    topics = {s: (fold["area"] == s).astype(float) for s in PRO_SUBJECTS}
    return codes, capability_targets(np.repeat("mmlu_pro", len(codes)), topics)


def plain_rows(y_base, answers, samples, targets, strata):
    """checkpoint_rows' rows from random questions alone, without an IRT model. `score_only` is what
    asking just the checkpoint gives: its score on them, minus the base's known one."""
    nothing, rows = np.zeros(len(y_base), dtype=bool), []
    for t, (y, asked) in enumerate(zip(answers, samples, strict=True)):
        for target, w in targets.items():
            change, se = difference_change(y, y_base, y_base, nothing, asked, strata, w)
            mine = asked[w[asked] > 0]
            wrong, right = mine[y_base[mine] == 0], mine[y_base[mine] == 1]
            rows.append({
                "step": t, "target": target, "estimate": change, "se": se, "unbiased": change,
                "unbiased_se": se, "asked_change": (y - y_base)[mine].mean(),
                "learned_rate": y[wrong].mean() if len(wrong) else 0.0,
                "forgot_rate": 1 - y[right].mean() if len(right) else 0.0,
                "parent_score": w @ y_base / w.sum(),
                "score_only": difference_change(y, y_base, 0 * y, nothing, asked, strata, w)[0],
            })  # fmt: skip
    return pd.DataFrame(rows)


def estimated(fold, prior, codes, targets, y_base, answers, k, rng, bank, problem=None):
    """(rows before the correction, panel, samples) of one run, with the fold's options.

    problem is the base's from all its answers, where it has answered them all."""
    n = len(answers)
    if not fold.get("irt", True):
        order = audit_order(codes, np.ones(len(codes), dtype=bool), rng, n * k, 0.0)
        panel, samples = order[:0], list(order.reshape(n, k))
        rows = plain_rows(y_base.astype(float), answers.astype(float), samples, targets, codes)
        rows = add_regression(rows, bank, y_base, answers, panel, samples, targets)
        return rows.assign(estimate=rows.regression), panel, samples
    if fold.get("base"):
        asked = fold["base"], fold["context"], codes, prior, codes, targets, k, n, rng, 0.0, bank
        y_base, problem, panel, samples = ask_base(y_base, *asked)
    else:
        panel, samples = questions(problem, prior, codes, targets, k, n, rng)
    rows = checkpoint_rows(problem, prior, answers, panel, samples, targets, codes)
    rows = add_regression(rows, bank, y_base, answers, panel, samples, targets)
    return rows, panel, samples


def learn(fold, ks, seed=0):
    """(prior, {k: corrections}) from a fold's training pairs."""
    codes, targets = prepare(fold)
    Y, ctx, train = fold["Y"], fold["context"], fold["train"]
    index = {n: i for i, n in enumerate(fold["names"])}
    bank, related = Y[fold["bank"]], np.asarray(fold["bank_lineage"])
    lineage = {m: p.lineage for p in train.itertuples() for m in (p.parent, p.child)}

    def make_problem(model):
        y = Y[index[model]]
        if fold.get("base"):  # the prior must know how inexact the base's ability is
            rng = np.random.default_rng([seed, index[model], 2])
            asked = audit_order(codes, np.ones(len(codes), dtype=bool), rng, fold["base"])
            y = np.where(np.isin(np.arange(len(y)), asked), y.astype(float), np.nan)
            return run_problem(y, ctx, codes, bank[related != lineage[model]])
        return run_problem(y, ctx, codes)

    with ThreadPoolExecutor(THREADS) as threads:
        models = sorted(set(train.parent) | set(train.child))
        problems = dict(zip(models, threads.map(make_problem, models), strict=True))
        prior = learn_prior_both_ways(
            [(Y[index[p.parent]], Y[index[p.child]], problems[p.parent], problems[p.child])
             for p in train.itertuples()]
        )  # fmt: skip

        def both_ways(job):
            (number, pair), k = job
            parts, mine = [], [index[pair.parent], index[pair.child]]
            # without the pair's own lineage, as for a new run
            free = bank[(related != pair.lineage) & ~np.isin(fold["bank"], mine)]
            for a, b in ((pair.parent, pair.child), (pair.child, pair.parent)):
                rng, y = np.random.default_rng([seed, number]), Y[index[b]]
                asked = Y[index[a]], y[None], k, rng, free, problems[a]
                rows = estimated(fold, prior, codes, targets, *asked)[0]
                truth = {t: np.average(y - Y[index[a]], weights=w) for t, w in targets.items()}
                rows = rows.assign(true_change=rows.target.map(truth), k=k)
                parts.append(rows.assign(pair=f"{a} > {b}"))
            return pd.concat(parts).assign(lineage=str(pair.lineage))

        jobs = [(p, k) for p in enumerate(train.itertuples()) for k in ks]
        rows = pd.concat(threads.map(both_ways, jobs), ignore_index=True)
    return prior, {k: learn_corrections(g) for k, g in rows.groupby("k")}


def random_change(y, y_base, k, strata, targets, rng):
    """The baseline without a model: the change on k random questions."""
    nothing = np.zeros(len(y), dtype=bool)
    sample = audit_order(strata, ~nothing, rng, k, 0.0)
    return {
        t: difference_change(y, y_base, y_base, nothing, sample, strata, w)[0]
        for t, w in targets.items()
    }


def follow(fold, learned, ks, seeds):
    """Rows for every test run, with the true changes next to the estimates."""
    prior, corrections = learned
    codes, targets = prepare(fold)
    Y, index, bank = fold["Y"], {n: i for i, n in enumerate(fold["names"])}, fold["Y"][fold["bank"]]
    public = pro_data.PUBLIC if fold.get("public") else {}
    bases = {base for _, _, base, _ in fold["runs"]}
    problems = {b: run_problem(Y[index[public.get(b, b)]], fold["context"], codes) for b in bases}

    def one(job):
        (run, lineage, base, checkpoints), k, seed = job
        answers = Y[[index[c] for c in checkpoints]]
        truth = {t: (answers - Y[index[base]]) @ w / w.sum() for t, w in targets.items()}
        own = zlib.crc32(run.encode())  # runs from the same base get different questions
        rng = np.random.default_rng([seed, own, 1])
        y_base = Y[index[base]].astype(float)
        plain = [random_change(y, y_base, k, codes, targets, rng) for y in answers]
        rng = np.random.default_rng([seed, own])
        known = Y[index[public.get(base, base)]]
        rows = estimated(fold, prior, codes, targets, known, answers, k, rng, bank, problems[base])
        rows = correct_rows(rows[0], corrections[k])
        overall = dict(enumerate(rows[rows.target == OVERALL].learned))
        rows = rows.assign(alone=rows.change, alone_overall=rows.step.map(overall))
        steps = zip(rows.target, rows.step, strict=True)
        rows["true_change"], rows["random"] = zip(
            *((truth[t][s], plain[s][t]) for t, s in steps), strict=True
        )
        rows["checkpoint"] = [checkpoints[s] for s in rows.step]
        return rows.assign(run=run, lineage=str(lineage), base=base, k=k, seed=seed)

    jobs = [(run, k, seed) for run in fold["runs"] for k in ks for seed in range(seeds)]
    with ThreadPoolExecutor(THREADS) as threads:
        return pd.concat(threads.map(one, jobs), ignore_index=True)


def as_live(rows, reach=15):
    """Saved rows with the look back over earlier checkpoints (cabench.track.follow_run): only
    checkpoints up to t are used for t, so the rows are what a live run would have given.
    `expected` stays the checkpoint's own, as there."""
    if not rows.step.max():
        return rows.assign(seen=rows.unbiased, seen_var=rows.sample_var)
    rows = rows.sort_values([*RUN, "target", "step"], ignore_index=True)
    values = np.zeros((len(rows), len(LOOK_BACK)))
    for _, g in rows.groupby([*RUN, "target"]):
        values[g.index] = np.column_stack(attend(g, run_attention(g.alone_overall, reach)))
    alone = rows.expected
    rows = rows.assign(**dict(zip(LOOK_BACK, values.T, strict=True)))
    return pd.concat([smooth_run(g, reach) for _, g in rows.groupby(RUN)]).assign(expected=alone)


def folds_of(source):
    """The folds of a source by name."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}, use one of {', '.join(SOURCES)}")
    if source == "pro":
        return pro_data.pro()
    if source.startswith("built_pro"):
        return pro_data.built_runs(*((0, 0) if source.endswith("dev") else (1, 1)))
    if source == "team_pro":
        return pro_data.team_pro()
    return pro_data.ladders_pro(final=source.endswith("final"))


def main():
    source, *options = sys.argv[1:]
    o = {"ks": "100,200", "seeds": "3", "name": source, "base": "0", "irt": "1", "public": "0",
         **dict(a.split("=") for a in options)}  # fmt: skip
    ks = [int(k) for k in o["ks"].split(",")]
    parts, past = [], []
    for number, fold in enumerate(folds_of(source)):
        fold |= {"base": int(o["base"]), "irt": o["irt"] == "1", "public": o["public"] == "1"}
        learned = learn(fold, ks)
        past += [m["past"].assign(fold=number) for c in learned[1].values() for m in c.values()]
        rows = follow(fold, learned, ks, int(o["seeds"])).assign(fold=number)
        parts.append(rows)
        new = rows[(rows.target == OVERALL) & (rows.k == ks[-1])]
        error = (new.change - new.true_change).abs().mean() * 100
        print(f"{source}: fold {number} done, overall error {error:.2f} points", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_parquet(OUT / f"{o['name']}.parquet", index=False)
    pd.concat(past).to_parquet(OUT / f"{o['name']}_past.parquet", index=False)


if __name__ == "__main__":
    main()
