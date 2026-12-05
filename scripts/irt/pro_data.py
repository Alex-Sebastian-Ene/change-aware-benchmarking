"""MMLU-Pro data for the change tracker: one fold format for every set of runs.

- pro: 409 public fine-tunes of the newer Open LLM Leaderboard, in five folds over lineages.
- built_runs: runs of eight checkpoints made of the same fine-tunes' real answers, most of which
  go wrong (docs/mmlu-pro-plan.md).
- team_pro: the team's own fine-tunes of Qwen2.5 and SmolLM2 (data/raw/finetune_evals).
- ladders_pro: Qwen2.5 damaged step by step (data/raw/ablation_testbed).

A fold is a dict: Y (models x questions), names, area (the subject of every question), context
(item parameters), bank (the rows of Y behind them, also used by cabench.regression), bank_lineage,
train (parent, child, lineage: the past fine-tunes the system learns from) and runs, a list of
(run, lineage, base, [checkpoints]). No model related to a fold's runs is in its bank or train.

The leaderboard's answers come from Wu et al.'s FAQ (github.com/skbwu/efficiently-evaluating-llms):
data/raw/faq/{bbh+gpqa+ifeval+math+musr,mmlu-pro}.zip, with data/raw/contents.parquet from the
Hugging Face dataset open-llm-leaderboard/contents for the parents.

Build once: uv run --group irt --group matrix python scripts/irt/pro_data.py
"""

import zipfile

import numpy as np
import pandas as pd
import torch
from efficbench import ROOT
from efficbench_pairs import lineage_groups
from run_experiment import FAMILY_DIST

from cabench.design import parameter_context
from cabench.irt import fit_mirt
from cabench.splits import behaviour_families

RAW, V2 = ROOT / "data/raw", ROOT / "data/processed/leaderboard_v2"
FINETUNE, TESTBED = RAW / "finetune_evals", RAW / "ablation_testbed"
OUT = ROOT / "results/irt/tracker"
N_FOLDS, N_DIMS = 5, 3
PER_FAMILY = 3  # models of one family in the item model, so that big families do not set it
TRAIN_PER_PARENT, TEST_PER_PARENT = 10, 25
OWN_FAMILIES = ("qwen", "smol")  # of the team's runs
LADDERS_PER_KIND = 3
PRO_SUBJECTS = {  # MMLU-Pro's questions come in this order
    "business": 789, "law": 1101, "psychology": 798, "biology": 717, "chemistry": 1132,
    "history": 381, "other": 924, "health": 818, "economics": 844, "math": 1351,
    "physics": 1299, "computer science": 410, "philosophy": 499, "engineering": 969,
}  # fmt: skip
PUBLIC = {  # our bases' names on the leaderboard
    "qwen2.5-0.5b-base": "Qwen__Qwen2.5-0.5B",
    "qwen2.5-1.5b-base": "Qwen__Qwen2.5-1.5B",
    "qwen2.5-7b-base": "Qwen__Qwen2.5-7B",
    "smollm2-1.7b-base": "HuggingFaceTB__SmolLM2-1.7B",
}


def build_v2():
    """The leaderboard's answers on all six benchmarks: they also tell which links are real."""

    def read(name):
        archive = zipfile.ZipFile(RAW / f"faq/{name}.zip")
        parts = [pd.read_csv(archive.open(f)) for f in ("M1.csv", "M2.csv")]
        return pd.concat(parts).drop_duplicates("model").set_index("model")

    first, pro = read("bbh+gpqa+ifeval+math+musr"), read("mmlu-pro")
    names = first.index.intersection(pro.index)
    answers = [d.loc[names].drop(columns=["created_date", "sha"]) for d in (first, pro)]
    Y = np.hstack([a.to_numpy(np.int8) for a in answers])
    assert set(np.unique(Y)) == {0, 1}
    task = answers[0].columns.str.replace(r"_\d+$", "", regex=True)
    task = np.r_[task, [f"mmlu_pro_{s}" for s in subjects()]]
    benchmark = [t.split("_")[0] if not t.startswith("mmlu") else "mmlu_pro" for t in task]
    info = pd.read_parquet(RAW / "contents.parquet")
    info.index = info.fullname.str.replace("/", "__")
    info = info[~info.index.duplicated()].reindex(names)
    V2.mkdir(parents=True, exist_ok=True)
    np.save(V2 / "Y.npy", Y)
    pd.DataFrame({"task": task, "benchmark": benchmark}).to_csv(V2 / "items.csv", index=False)
    models = pd.DataFrame(
        {"model": names, "parent": info["Base Model"].str.replace("/", "__").to_numpy(),
         "type": info.Type.to_numpy(), "flagged": info.Flagged.to_numpy()}
    )  # fmt: skip
    models.to_csv(V2 / "models.csv", index=False)
    print(f"leaderboard v2: {Y.shape[0]} models, {Y.shape[1]} questions")


def unrelated(Y, parents, children):
    """Pairs whose child is no more like its parent than any other model is: the correlation of
    their answers once question difficulty and overall ability are removed."""
    ease = Y.mean(0)
    known = np.linalg.qr(np.column_stack([np.ones(len(ease)), ease, ease * (1 - ease)]))[0]

    def residual(rows):
        R = Y[rows] - ease
        R -= (R @ known) @ known.T
        return R / np.linalg.norm(R, axis=1, keepdims=True)

    return (residual(parents) * residual(children)).sum(1) < 0.02


def context(Y, name, n_dims=N_DIMS):
    """Item parameters, fitted once per name and saved."""
    path = OUT / "fits" / f"{name}_D{n_dims}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        theta, alpha, beta, _ = fit_mirt(Y, n_dims, seed=0, device=device)
        np.savez(path, theta=theta, alpha=alpha, beta=beta)
    fit = np.load(path)
    return parameter_context(fit["theta"], fit["alpha"], fit["beta"])


def capped(pairs, n, rng):
    """At most n children of every parent, so one much-tuned base does not dominate."""
    order = pairs.iloc[rng.permutation(len(pairs))]
    return order.groupby("parent").head(n).sort_index()


def leaderboard():
    """(MMLU-Pro answers, names, every model's lineage, the real parent-child pairs).

    Which links are real, and the lineages, are decided on all six benchmarks."""
    Y = np.load(V2 / "Y.npy").astype(np.float32)
    models, items = pd.read_csv(V2 / "models.csv"), pd.read_csv(V2 / "items.csv")
    names = models.model.to_numpy()
    index = {n: i for i, n in enumerate(names)}
    linked = models.parent.isin(index) & (models.parent != models.model)
    pairs = models[linked].rename(columns={"model": "child"})[["parent", "child", "type"]]
    wrong_link = unrelated(Y, *[[index[m] for m in pairs[side]] for side in ("parent", "child")])
    pairs = pairs[~wrong_link].reset_index(drop=True)
    links = models.dropna(subset="parent").rename(columns={"model": "child"})[["child", "parent"]]
    group = lineage_groups(names, behaviour_families(Y, FAMILY_DIST), links)
    lineage = np.array([group[n] for n in names])
    pairs["lineage"] = pairs.child.map(group)
    print(f"{len(pairs)} pairs, {wrong_link.sum()} wrong links left out, "
          f"{pairs.lineage.nunique()} lineages")  # fmt: skip
    return Y[:, items.benchmark == "mmlu_pro"], names, lineage, pairs


def subjects():
    """The subject of every MMLU-Pro question, in the leaderboard's order."""
    return np.repeat(list(PRO_SUBJECTS), list(PRO_SUBJECTS.values()))


def bank_rows(lineage, left_out, rng):
    """At most PER_FAMILY models of every lineage that is not left out, for the item model."""
    free = pd.Series(np.flatnonzero(~np.isin(lineage, list(left_out))))
    free = free.iloc[rng.permutation(len(free))]
    return np.sort(free.groupby(lineage[free]).head(PER_FAMILY))


def pro():
    """Five folds over lineages: every fold follows one child of each test pair from its parent."""
    Y, names, lineage, pairs = leaderboard()
    lineages = np.random.default_rng(0).permutation(pairs.lineage.unique())
    for fold, held_out in enumerate(np.array_split(lineages, N_FOLDS)):
        rng = np.random.default_rng(fold)
        bank = bank_rows(lineage, held_out, rng)
        tested = pairs.lineage.isin(held_out)
        test = capped(pairs[tested], TEST_PER_PARENT, rng)
        train = capped(pairs[~tested], TRAIN_PER_PARENT, rng)
        runs = [(p.child, p.lineage, p.parent, [p.child]) for p in test.itertuples()]
        print(f"fold {fold}: item model on {len(bank)} models, {len(train)} training pairs, "
              f"{len(runs)} test pairs", flush=True)  # fmt: skip
        yield {"Y": Y, "names": names, "area": subjects(), "bank": bank,
               "context": context(Y[bank], f"pro_fold{fold}"), "bank_lineage": lineage[bank],
               "train": train, "runs": runs}  # fmt: skip


GUESS_SHARE = {  # share of the answers that are guesses, at checkpoints 1 to 8
    "sudden collapse": (0, 0, 0, 0, 1, 1, 1, 1),
    "slow collapse": (0, 0, 0, 0.1, 0.2, 0.35, 0.5, 0.7),
    "recovery": (0, 0, 0, 0.5, 0.5, 0, 0, 0),
}
CASES = ("healthy", "specialised", "forgetting", "sudden collapse", "slow collapse", "recovery")
CHANCE = 0.1  # MMLU-Pro has ten options


def built_run(case, y_base, y_child, y_donor, at, rng):
    """Eight checkpoints made of real answers: steps x questions.

    Every question switches from the base's answer to the fine-tune's at a random moment. `at` is
    the subject that moves alone, y_donor the model that it moves to."""
    moment, when_broken = rng.random((2, len(y_base)))
    guess = rng.random(len(y_base)) < CHANCE
    steps = []
    for t in range(8):
        turned = moment < (t + 1) / 8
        y = np.where(turned, y_child, y_base)
        if case == "specialised":
            y = np.where(turned & at, y_donor, y)
        share, where = GUESS_SHARE.get(case, (0,) * 8)[t], True
        if case == "forgetting":
            share, where = GUESS_SHARE["slow collapse"][t], at
        steps.append(np.where(where & (when_broken < share), guess, y))
    return np.array(steps, dtype=np.float32)


def built_runs(part, again=0):
    """pro's folds with runs that go wrong, from one fine-tune per lineage.

    part 0 is for development and part 1 for the final test; they share no lineage. The subject
    that moves alone rotates. Its donor is the held-out model that is best at it. again draws other
    fine-tunes and takes other subjects."""
    number = 0
    for fold in pro():
        Y, area = fold["Y"], fold["area"]
        index = {n: i for i, n in enumerate(fold["names"])}
        real = pd.DataFrame(fold["runs"], columns=["child", "lineage", "base", "steps"])
        held_out = np.array([index[m] for m in {*real.child, *real.base}])
        answers, names, runs = [], [], []
        for lineage in sorted(real.lineage.unique()):
            number += 1
            if number % 2 != part:
                continue
            pair = real[real.lineage == lineage].sample(1, random_state=number + 1000 * again)
            pair = pair.iloc[0]
            at = area == list(PRO_SUBJECTS)[(number // 2 + 5 * again) % len(PRO_SUBJECTS)]
            donor = held_out[Y[held_out][:, at].mean(1).argmax()]
            y_base, y_child = Y[index[pair.base]], Y[index[pair.child]]
            for case in CASES:
                # every case of a base shares its moments, so the cases differ only in the damage
                rng = np.random.default_rng([number, again] if again else number)
                steps = built_run(case, y_base, y_child, Y[donor], at, rng)
                run = f"{case} | {area[at][0]} | {pair.base}"
                checkpoints = [f"{run} {t + 1}" for t in range(8)]
                answers.append(steps)
                names += checkpoints
                runs.append((run, lineage, pair.base, checkpoints))
        yield {**fold, "Y": np.vstack([Y, *answers]), "names": np.r_[fold["names"], names],
               "runs": runs}  # fmt: skip


def own_runs(answers, names, runs):
    """One fold that follows our own runs, with all history unrelated to their bases.

    answers are in the leaderboard's order, NaN on the questions that a file leaves out. Those are
    dropped for every model."""
    Y, known, lineage, pairs = leaderboard()
    asked = np.isfinite(answers).all(0)
    related = {g for n, g in zip(known, lineage, strict=True)
               if any(f in n.lower() for f in OWN_FAMILIES)}  # fmt: skip
    rng = np.random.default_rng(0)
    bank = bank_rows(lineage, related, rng)
    ctx = context(Y[bank], "pro_own")
    ctx = parameter_context(ctx["theta"], ctx["alpha"][asked], ctx["beta"][asked])
    train = capped(pairs[~pairs.lineage.isin(related)], TRAIN_PER_PARENT, rng)
    print(f"item model on {len(bank)} models, {len(train)} training pairs, {len(runs)} runs, "
          f"{asked.sum()} questions", flush=True)  # fmt: skip
    # the leaderboard has the same bases under other names, and they are not used
    return {"Y": np.vstack([Y[:, asked], answers[:, asked]]).astype(np.float32),
            "names": np.r_[known, names], "area": subjects()[asked], "context": ctx, "bank": bank,
            "bank_lineage": lineage[bank], "train": train, "runs": runs}  # fmt: skip


def our_answers(folder, file):
    """(models, answers) of one of our MMLU-Pro files in the leaderboard's order."""
    data = np.load(folder / file)
    order = pd.read_csv(FINETUNE / "questions.csv", low_memory=False)
    order = order[order.set == "mmlu_pro"].question_id.astype(str)
    place = pd.Series(range(len(order)), index=order)
    correct = np.full((len(data["models"]), len(order)), np.nan)
    correct[:, place[data["questions"].astype(str)]] = data["correct"]
    correct[correct < 0] = np.nan
    return data["models"].astype(str), correct


def team_pro():
    """The team's fine-tunes. A twin (the first checkpoint trained again) is a run of one
    checkpoint from its twin."""
    names, answers = our_answers(FINETUNE, "responses_mmlu_pro_exam.npz")
    models = pd.read_csv(FINETUNE / "models.csv").set_index("model").loc[names].reset_index()
    keep = models.kind.isin(["base", "checkpoint", "twin"]).to_numpy()
    runs = [(twin.model, twin.base, twin.twin_of, [twin.model])
            for twin in models[models.kind == "twin"].itertuples()]  # fmt: skip
    for run, steps in models[models.kind == "checkpoint"].groupby("run"):
        base = steps.base.iloc[0]
        runs.append((run, base, base, list(steps.sort_values("step").model)))
    yield own_runs(answers[keep], names[keep], sorted(runs))


def ladders_pro(final=False):
    """Damaged models as runs of four checkpoints. The development ladders are the first
    LADDERS_PER_KIND of every kind (by name), the final ones all after twice that."""
    names, answers = our_answers(TESTBED, "responses_mmlu_pro.npz")
    variants = pd.read_csv(TESTBED / "variants.csv")
    ladders = variants.dropna(subset=["ladder"]).fillna({"select": "", "layers": ""})
    kinds = ladders.drop_duplicates("ladder").sort_values("ladder")
    rank = kinds.groupby(["base", "kind", "select", "layers"]).cumcount()
    chosen = kinds.ladder[rank >= 2 * LADDERS_PER_KIND if final else rank < LADDERS_PER_KIND]
    variants = variants[(variants.stage == 0) | variants.ladder.isin(chosen)]
    row = {n: i for i, n in enumerate(names)}
    runs = [
        (ladder, g.base.iloc[0], g.base.iloc[0] + "-base", list(g["name"]))
        for ladder, g in variants[variants.stage > 0].sort_values("stage").groupby("ladder")
    ]
    yield own_runs(answers[[row[n] for n in variants.name]], variants.name, runs)


if __name__ == "__main__":
    build_v2()
