"""Estimate how far a fine-tuned checkpoint's MMLU-Pro score has moved from its base, from its
answers to 100 or 200 questions and how sure it is of every option. tracker.py only reads the
answers.

A folder of runs is like data/raw/own_evals: a folder per model, with its answers to all questions
and its model.json. The estimate reads a checkpoint's answers to the asked questions only, the
others are there for `true_change`. Half of the asked ones are chosen for the base with the help of
public models, the others are random. Two models read them, and the change is their weighted
average:

- cabench.options reads how sure the checkpoint is. What that says about a change is learned from
  our past runs (PAST), most from those whose base is about as good, never from the tested base.
- ItemModel reads right and wrong. It is the item model of MBAT (tracker_mbat.py), without its
  choice of questions, and is learned from public models. It expects a small change, as in past
  fine-tunes, or a large one, as between two public models that are far APART.

No public model of the FAMILIES of the folder's bases is used. Subjects have the first model only.
All bars are wider for a large change than for a small one (GROW).

Run: uv run --group irt --group matrix python scripts/irt/tracker_confidence.py [folder ...]
Without a folder it follows the past runs. Writes results/irt/tracker/confidence_<folder>.parquet, a
row per checkpoint, target (the subjects and `overall`), number of questions k and seed, with
`change`, half of its 80% and 95% bars (`half80`, `half95`), the `verdict` and `true_change`. 0.01
is one point.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache, cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import pro_data
from pro_data import FINETUNE, OUT, PRO_SUBJECTS, RAW
from scipy.special import expit, logit

from cabench.design import infer_theta
from cabench.options import (
    LETTERS,
    OptionBase,
    OptionModel,
    answered_right,
    bank_panel,
    learn_options,
)
from cabench.track import OVERALL

# Our past runs: {folder: number of runs}. The number is checked, so that no test run that is put
# there is learned from by mistake.
PAST = {
    RAW / "own_evals": 6,
    RAW / "own_evals_held_out": 6,
    RAW / "own_evals_held_out/maths_qlora": 4,
}
# {number of questions k: the item model's usual error with k questions}, from public fine-tunes
ITEM_ERROR = {100: 0.017, 200: 0.014}
# Error of the option model that its variance does not show. The first is chosen on public
# fine-tunes of Llama 2 and Mistral, the second, for subjects, on our past runs.
UNSEEN, UNSEEN_SUBJECT = 0.007, 0.015
BARS = {"half80": 1.2816, "half95": 1.96}  # half an interval, in standard errors
# The error of a change also grows by this much of the change, because large changes are missed by
# more, mostly read too small. For the whole benchmark it is kept although a blind test did not show
# that it helps by the rule set before (docs/decision-log.md, 2026-12-26). For subjects it was
# chosen on fine-tunes whose results were known, and is not tested on new ones yet (2026-12-28).
GROW = 0.2
# Few past fine-tunes changed a lot, so alone they make the item model read large changes too small.
# It therefore also expects, with this chance before it reads an answer, a change like that between
# two public models of other families whose accuracies are APART. Chosen on older public
# fine-tunes, then checked once on newer ones (docs/decision-log.md, 2026-12-27).
LARGE, APART = 0.4, (0.05, 0.4)
# The verdict: dropped or gained by more than CHANGED, or the same within SAME. With 100 or 200
# questions no bar fits within one point, so the second limit is wider.
CHANGED, SAME = 0.01, 0.02
SEEDS, THREADS = 3, 6
PANELS = 12  # of every base, for its runs' checkpoints to take in a random order
QUESTIONS = 3000  # that the prior learns from, drawn for every base, to save time
NEAR = 0.1  # accuracy between two bases at which one counts exp(-1) as much for the other
LEAST = 0.25  # what the least alike base counts at least, where the most alike one counts 1
# What the public models of a family have in common, in their name, their base's or their
# architecture. The spelled-out names hide it. Dolphin, Nephilim and philosophy have a phi too.
FAMILIES = {
    "qwen": "qwen",
    "smol": "smol|superthoughts-lite|elevate360m",
    "olmo": "olmo",
    "phi": "phi(?![ln])|ph3unsloth|fp4-14b",
    "falcon": "falcon",
    "granite": "granite",
}
AREA = pro_data.subjects()
CODES = pd.Categorical(AREA, list(PRO_SUBJECTS)).codes.astype(int)
TARGETS = {OVERALL: np.ones(len(AREA))} | {s: (AREA == s).astype(float) for s in PRO_SUBJECTS}
CASE = ["run", "base", "checkpoint", "step", "k", "seed", "panel"]
FOUND = ["target", "change", *BARS, "verdict", "true_change"]


def verdict(change, half):
    """What can be said when the true change is within `half` of `change`."""
    low, high = change - half, change + half
    said = [high < -CHANGED, low > CHANGED, (low > -SAME) & (high < SAME)]
    return np.select(said, ["dropped", "gained", "same"], "unsure")


def family_of(base):
    for family, name in FAMILIES.items():
        if re.search(name, base.lower()):
            return family
    raise ValueError(f"{base} is of no family in FAMILIES, so its relatives would be used")


def public_answers(families):
    """What public models of other families got right: (a few models of every lineage, the parents
    of past fine-tunes, these fine-tunes in the same order)."""
    Y, names, lineage, pairs = pro_data.leaderboard()
    info = pd.read_parquet(RAW / "contents.parquet").drop_duplicates("fullname")
    info = info.set_index(info.fullname.str.replace("/", "__")).reindex(names).fillna("")
    about = info.index.to_series() + " " + info["Base Model"] + " " + info.Architecture
    names_of = "|".join(FAMILIES[f] for f in families) or "(?!)"  # without a family, nothing
    related = about.str.lower().str.contains(names_of).to_numpy()
    related, rng = set(lineage[related]), np.random.default_rng(0)
    bank = pro_data.bank_rows(lineage, related, rng)
    past = pairs[~pairs.lineage.isin(related)]
    past = pro_data.capped(past, pro_data.TRAIN_PER_PARENT, rng)
    row = {n: i for i, n in enumerate(names)}
    return Y[bank], Y[past.parent.map(row)], Y[past.child.map(row)]


class ItemModel:
    """How good a checkpoint is, from right and wrong, in the three dimensions of an item model of
    the public models. Two expectations are held of it: that it is as near its base as past
    fine-tunes were to theirs, or, with the chance LARGE, as far as two public models whose
    accuracies are APART. Each gives a change, and the asked answers decide how much each one
    counts. The change is what the
    model predicts for the checkpoint less what it predicts for the base, except on the asked
    questions, where both answers are known."""

    def __init__(self, bank, parents, children, name):
        self.context = pro_data.context(bank, name)
        one, other = np.triu_indices(len(bank), 1)
        score, ability = bank.mean(1, dtype=float), self.ability(bank)
        apart = np.abs(score[one] - score[other])
        far = (apart >= APART[0]) & (apart <= APART[1])
        if not far.any():
            raise ValueError(f"{name}: no two public models are far enough apart")
        self.near = self.expected(self.ability(children) - self.ability(parents))
        self.far = self.expected(ability[one[far]] - ability[other[far]])

    def ability(self, answers):
        """Of models that have answered everything."""
        return self.context["infer"](answers, np.arange(answers.shape[1]))

    @staticmethod
    def expected(moved):
        """The precision of a normal distribution around the base, from known moves in ability."""
        moment = moved.T @ moved / len(moved)
        ridge = 1e-3 * max(np.trace(moment) / len(moment), 1e-3)
        return np.linalg.inv(moment + ridge * np.eye(len(moment)))

    def read(self, answers, asked, start, precision):
        """(the checkpoint's most likely ability, the log-probability of its answers) under one
        expectation. The second is over all abilities, by Laplace's approximation."""
        alpha, beta = self.context["alpha"], self.context["beta"]
        items = alpha, beta, self.context["theta"]
        now = infer_theta(answers[None], asked, *items, prior=(start, precision))[0]
        z, moved = alpha[asked] @ now - beta[asked], now - start
        p = expit(z)
        peak = (alpha[asked].T * (p * (1 - p))) @ alpha[asked] + precision
        fit = (answers * z - np.logaddexp(0, z)).sum() - moved @ precision @ moved / 2
        return now, fit + (np.linalg.slogdet(precision)[1] - np.linalg.slogdet(peak)[1]) / 2

    def change(self, base, answers, asked):
        """base has the base's answers to all questions, answers the checkpoint's to those asked."""
        start = self.ability(base[None])[0]
        (near, fit), (far, far_fit) = (
            self.read(answers, asked, start, precision) for precision in (self.near, self.far)
        )
        large = expit(logit(LARGE) + far_fit - fit)  # the chance of a large one, answers read
        near, far, before = self.context["predict"](np.vstack([near, far, start]))
        moved = (1 - large) * near + large * far - before
        moved[asked] = answers - base[asked]
        return moved.mean()


def option_table(file, questions):
    """Questions x LETTERS log-probabilities from a model's file, NaN where there is no option."""
    table = pd.read_parquet(file).set_index("question_id").loc[questions.question_id.astype(str)]
    ll = np.full((len(table), LETTERS), np.nan, np.float32)  # float16 makes ties
    there = np.arange(LETTERS) < table.ll.str.len().to_numpy()[:, None]
    ll[there] = np.concatenate(table.ll.to_numpy())
    if (table.answer.to_numpy() != questions.answer).any() or (
        np.nanargmax(ll, 1) != table.pred
    ).any():
        raise ValueError(f"{file}: not the options that were scored")
    return ll


class Runs:
    """The runs in a folder. model.json names the base that a checkpoint started from. Models that
    are neither a base nor a step of a run are left out, and so is what a run that never finished
    left: a single checkpoint. `origin` has a base's name on Hugging Face, whoever uploaded it."""

    def __init__(self, folder):
        questions = pd.read_csv(FINETUNE / "questions.csv", low_memory=False)
        questions = questions[questions.set == "mmlu_pro"]
        self.right, self.ll, self.origin = questions.answer.to_numpy(np.int64), {}, {}
        bases, steps = {}, {}
        for file in sorted(Path(folder).glob("*/mmlu_pro-exam.parquet")):
            name, about = file.parent.name, json.loads((file.parent / "model.json").read_text())
            row, step = about.get("lineage_row"), re.fullmatch(r"(.+)-step(\d+)", name)
            if row and not step:
                continue
            if row:
                run = step[1], (row["base_repo"], row["base_sha"])
                steps.setdefault(run, []).append((int(step[2]), name))
            else:
                bases[about["repo"], about["revision"]] = name
                self.origin[name] = about["repo"].split("/")[-1].lower()
            self.ll[name] = option_table(file, questions)
        self.runs = [(run, bases[b], [m for _, m in sorted(s)]) for (run, b), s in steps.items()
                     if len(s) > 1]  # fmt: skip
        if not self.runs:
            raise ValueError(f"{folder} has no run with two checkpoints or more")
        self.families = sorted({family_of(self.origin[base]) for _, base, _ in self.runs})
        self.base, self.panel = cache(self.base), cache(self.panel)

    @cached_property
    def public(self):
        return public_answers(self.families)

    @cached_property
    def item_model(self):
        return ItemModel(*self.public, "pro_without_" + "_".join(self.families))

    def base(self, name):
        return OptionBase(self.ll[name], self.right)

    def panel(self, base, number):
        """Questions for a checkpoint of this base, chosen and random in turn. Chosen ones alone
        change more than the benchmark does. The whole counts twice in their choice."""
        rng, weights = np.random.default_rng([0, number, 5]), [TARGETS[OVERALL], *TARGETS.values()]
        half = max(ITEM_ERROR) // 2
        chosen = bank_panel(self.public[0], self.base(base).right, weights, CODES, half, rng)
        others = np.setdiff1d(np.arange(len(self.right)), chosen)
        rng = np.random.default_rng([number, *self.origin[base].encode()])
        return np.column_stack([chosen, rng.permutation(others)[:half]]).ravel()

    def cases(self, seeds):
        """A row per checkpoint, k and seed, with the number of its panel."""
        rows = []
        for run, base, steps in self.runs:
            for seed in range(seeds):
                turns = np.random.default_rng([seed, *run.encode()]).permutation(PANELS)
                rows += [(run, base, m, i, k, seed, turns[i % PANELS])
                         for i, m in enumerate(steps) for k in ITEM_ERROR]  # fmt: skip
        return pd.DataFrame(rows, columns=CASE)


class Confidence:
    """What our past runs teach about a run of another base."""

    def __init__(self, folders=PAST):
        self.past = []  # (its folder's Runs, base, checkpoints)
        for folder, number in folders.items():
            runs, steps = Runs(folder), {}
            if len(runs.runs) != number:
                raise ValueError(f"{folder} has {len(runs.runs)} runs and not {number}")
            for _, base, checkpoints in runs.runs:
                steps.setdefault(base, []).extend(checkpoints)
            self.past += [(runs, base, sorted(steps[base])) for base in sorted(steps)]

    def prior(self, base, accuracy):
        """The option model's prior for a run of this base, by its name on Hugging Face."""
        past, gap = [], {}
        for runs, name, checkpoints in self.past:
            if (other := runs.origin[name]) != base:
                rng = np.random.default_rng([len(past), 7])
                items = rng.permutation(len(runs.right))[:QUESTIONS]
                known = OptionBase(runs.ll[name][items], runs.right[items])
                past.append((known, [runs.ll[m][items] for m in checkpoints], other))
                gap[other] = abs(runs.base(name).right.mean() - accuracy)
        best = min(gap.values())
        near = {b: max(LEAST, np.exp((best - g) / NEAR)) for b, g in gap.items()}
        return learn_options(past, near)

    def follow(self, runs, seeds=SEEDS):
        """The changes of all checkpoints of these runs, a row per case and target."""
        parts, items = [], runs.item_model
        for name, cases in runs.cases(seeds).groupby("base"):
            base = runs.base(name)
            model = OptionModel(base, self.prior(runs.origin[name], base.right.mean()))

            def one(r, base=base, model=model):
                asked, ll = runs.panel(r.base, r.panel)[: r.k], runs.ll[r.checkpoint]
                right = answered_right(ll, runs.right)
                found = model.changes(ll[asked], asked, TARGETS).set_index("target")
                error = np.sqrt(found.variance + UNSEEN_SUBJECT**2)
                # The whole benchmark: each model counts more, the smaller its error is. The errors
                # are averaged as if both always missed on the same side, to be careful.
                s, m = np.sqrt(found.variance[OVERALL] + UNSEEN**2), ITEM_ERROR[r.k]
                w, other = m**2 / (m**2 + s**2), items.change(base.right, right[asked], asked)
                found.loc[OVERALL, "change"] = w * found.change[OVERALL] + (1 - w) * other
                error[OVERALL] = w * s + (1 - w) * m
                error = np.hypot(error, GROW * found.change)
                for bar, wide in BARS.items():
                    found[bar] = wide * error
                found["verdict"] = verdict(found.change, found.half80)
                gain = right - base.right
                found["true_change"] = [np.average(gain, weights=TARGETS[t]) for t in found.index]
                return found.reset_index().assign(**r._asdict())

            with ThreadPoolExecutor(THREADS) as threads:
                parts += threads.map(one, cases.itertuples(index=False))
        return pd.concat(parts, ignore_index=True)[[*CASE, *FOUND]]


def main():
    confidence = Confidence()
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in map(Path, sys.argv[1:] or PAST):
        rows = confidence.follow(Runs(folder))
        rows.to_parquet(OUT / f"confidence_{folder.name}.parquet", index=False)
        rows = rows[rows.target == OVERALL]
        miss = 100 * (rows.change - rows.true_change)
        told = rows.assign(error=miss.abs(), high=miss)
        for bar in BARS:
            told[bar.replace("half", "held")] = miss.abs() <= 100 * rows[bar]
        shown = ["error", "high", "held80", "held95"]
        print(told.groupby(["run", "k"])[shown].mean().unstack().round(2).to_string())
        print(rows.groupby(["run", "k"]).verdict.value_counts().unstack(fill_value=0), flush=True)


if __name__ == "__main__":
    main()
