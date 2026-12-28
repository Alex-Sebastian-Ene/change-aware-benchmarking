"""Estimate a model's MMLU-Pro score without a parent: roughly from 100 or 200 questions, to within
a point on average from 1,000, to about 0.6 points from 2,000 and to about 0.4 from 4,000.
tracker_confidence.py needs the parent, and is surer with one.

With 100 or 200 questions (ERROR) two estimates are averaged, half and half:

- by_answers reads right and wrong: the kernel regression of cabench.regression, from the answers
  of public models to the same questions.
- by_options reads how sure the model is: the option model of cabench.options, with the average of
  our other scored models (Consensus) in the place of the parent. What a distance from that average
  says is learned from our own models (tracker_confidence.PAST), each family against the others.

Each alone is off for strong models, the first too low and the second too high. The halves are not
tuned: our models are of four families only.

With more questions (CHECKED), all of them random, public models that are about as good predict
every answer, and the asked questions correct the prediction (`checked`). That has no bias, however
strong or new the model is, so its bars hold for strong models too. It reads right and wrong only:
how sure the model is added almost nothing there.

Nothing is learned from the family of the tested model, neither from ours nor from public ones. A
model of no family in tracker_confidence.FAMILIES counts as new, and all others are used for it. If
it has public relatives after all, its estimate is better than an honest test would allow.

A folder is like data/raw/own_evals, and every model in it gets a score, parents too. The estimate
reads the asked questions only, the others are there for `true_score`.

Run: uv run --group irt --group matrix python scripts/irt/score_confidence.py [folder ...]
Without a folder it scores our own models. Writes results/irt/tracker/score_<folder>.parquet, a row
per model, target (the subjects and `overall`), number of questions k and seed, with `score`, half
of its 80% and 95% bars (`half80`, `half95`), both estimates (none for CHECKED) and `true_score`.
0.01 is one point.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pro_data
import tracker_confidence as tc
from scipy.stats import t as student

from cabench.options import Consensus, OptionModel, answered_right, bank_panel, learn_options
from cabench.regression import regress
from cabench.sampling import audit_order, difference_change
from cabench.track import OVERALL

# {number of questions k: usual error (root mean square) of the overall score and of a subject's},
# on our own models with their family left out. Every family counts the same, and so does every base
# in it.
ERROR = {100: (0.0142, 0.0259), 200: (0.0140, 0.0256)}
# The bars are wider than those of a normal error, because four families say little about a fifth.
# They are the same for every model, and too narrow for strong ones: of our models above 40%, the
# 80% bar held for 38 to 96%, by base and k.
FAMILIES_SEEN = 4
BARS = {f"half{level}": student.ppf(0.5 + level / 200, FAMILIES_SEEN - 1) for level in (80, 95)}
CHECKED = (1000, 2000, 3000, 4000)  # numbers of questions for `checked`
NEAREST, RIDGE = 600, 0.5  # public models that predict the answers, and how much they are smoothed
SEEDS, THREADS = 4, 6
PER_BASE = 4  # models of a base that the prior learns from, the base with them
NEW = "new"  # the family of a model that is of none
COLUMNS = ["model", "base", "family", "k", "seed", "target", "score", *BARS, "by_answers",
           "by_options", "true_score"]  # fmt: skip


def family_of(origin):
    try:
        return tc.family_of(origin)
    except ValueError:
        return NEW


def checked(bank, right, asked, targets):
    """(scores, their standard errors) for every target, from a stratified random sample `asked`.

    One half of the sample chooses and feeds the public models that predict all answers, the other
    half corrects them, and the other way round. So no answer checks what was made with it."""
    nothing, strength, found = np.zeros(len(right), dtype=bool), bank.mean(1), []
    for use, check in ((asked[::2], asked[1::2]), (asked[1::2], asked[::2])):
        near = np.argsort(np.abs(strength - right[use].mean()), kind="stable")[:NEAREST]
        alike = bank[near]
        p = regress(alike[:, use], alike, right[None, use], RIDGE)[0][0]
        found.append([difference_change(right, 0 * right, p, nothing, check, tc.CODES, w)
                      for w in targets])  # fmt: skip
    found = np.array(found, dtype=float)
    return found[..., 0].mean(0), np.sqrt((found[..., 1] ** 2).sum(0)) / 2


class Models:
    """All models in some folders, by name: log-probabilities `ll` and, in the table `about`, the
    base and family of each and whether it is a base itself."""

    def __init__(self, folders):
        questions = pd.read_csv(tc.FINETUNE / "questions.csv", low_memory=False)
        questions = questions[questions.set == "mmlu_pro"]
        self.right, self.ll, rows = questions.answer.to_numpy(np.int64), {}, []
        for file in (f for d in folders for f in sorted(Path(d).glob("*/mmlu_pro-exam.parquet"))):
            name, about = file.parent.name, json.loads((file.parent / "model.json").read_text())
            if name in self.ll:  # some bases are in two folders
                continue
            row = about.get("lineage_row")
            base = (row["base_repo"] if row else about["repo"]).split("/")[-1].lower()
            self.ll[name] = tc.option_table(file, questions)
            rows.append((name, base, family_of(base), not row))
        if not rows:
            raise ValueError(f"no scored model in {', '.join(map(str, folders))}")
        self.about = pd.DataFrame(rows, columns=["model", "base", "family", "is_base"])


class Alone:
    """What our scored models and the public ones teach about a model without a parent."""

    def __init__(self, folders=tuple(tc.PAST)):
        self.past = Models(folders)
        self.public, self.reader = cache(self.public), cache(self.reader)

    def public(self, families):
        """(answers of public models that are not of these families, traits of the questions)."""
        known = [f for f in families if f != NEW]
        bank = tc.public_answers(known)[0]
        items = pro_data.context(bank, "pro_without_" + ("_".join(known) or "none"))
        ease = items["alpha"] @ items["theta"].mean(0) - items["beta"]
        traits = np.column_stack([items["alpha"], ease])
        return bank, (traits - traits.mean(0)) / np.maximum(traits.std(0), 1e-9)

    def panel(self, families, number):
        """Questions for any model, chosen and random in turn."""
        weights, half = [tc.TARGETS[OVERALL], *tc.TARGETS.values()], max(ERROR) // 2
        bank, rng = self.public(families)[0], np.random.default_rng([number, 1])
        chosen = bank_panel(bank, None, weights, tc.CODES, half, rng)
        others = np.setdiff1d(np.arange(bank.shape[1]), chosen)
        others = np.random.default_rng([number, 2]).permutation(others)[:half]
        return np.column_stack([chosen, others]).ravel()

    def reader(self, family, families):
        """The option model for a model of this family. families are those that the public models
        are not of."""
        past, right, traits = self.past, self.past.right, self.public(families)[1]
        others = past.about[past.about.family != family]
        bases = others[others.is_base]
        if bases.family.nunique() < 2:
            raise ValueError(f"no two families of scored bases are left to learn from for {family}")
        items = np.random.default_rng(0).permutation(len(right))[: tc.QUESTIONS]

        def average(models, at=slice(None)):
            return Consensus([past.ll[m][at] for m in models], right[at], traits[at])

        learned = []
        for f in bases.family.unique():
            models = others[others.family == f].groupby("base").head(PER_BASE).model
            learned.append((average(bases[bases.family != f].model, items),
                            [past.ll[m][items] for m in models], f))  # fmt: skip
        prior = learn_options(learned, dict.fromkeys(bases.family.unique(), 1))
        return OptionModel(average(bases.model), prior)

    def score(self, models, seeds=SEEDS):
        """The scores of all these models, a row per model, k, seed and target."""
        families = tuple(sorted(set(models.about.family)))
        bank, names = self.public(families)[0], list(tc.TARGETS)
        weights = np.column_stack([w / w.sum() for w in tc.TARGETS.values()]).astype(bank.dtype)
        scores, panels = bank @ weights, [self.panel(families, s) for s in range(seeds)]
        for family in set(models.about.family):
            self.reader(family, families)  # learned once, before the threads need it

        everything = np.ones(bank.shape[1], dtype=bool)
        samples = [audit_order(tc.CODES, everything, np.random.default_rng([s, 3]),
                               max(CHECKED, default=0), 1.0) for s in range(seeds)]  # fmt: skip

        def one(case):
            about, k, seed = case
            ll = models.ll[about.model]
            right = answered_right(ll, models.right).astype(bank.dtype)
            rows = {"model": about.model, "base": about.base, "family": about.family, "k": k}
            rows |= {"seed": seed, "target": names, "true_score": right @ weights}
            if k in CHECKED:
                score, error = checked(bank, right, samples[seed][:k], tc.TARGETS.values())
                bars = {bar: wide * error for bar, wide in tc.BARS.items()}
                none = {"by_answers": np.nan, "by_options": np.nan}
                return pd.DataFrame(rows | {"score": score} | bars | none)[COLUMNS]
            asked = panels[seed][:k]
            by_answers = regress(bank[:, asked], scores, right[None, asked])[0][0]
            model = self.reader(about.family, families)
            by_options = model.changes(ll[asked], asked, tc.TARGETS).change.to_numpy()
            by_options = by_options + model.base.right @ weights
            rows |= {"score": (by_answers + by_options) / 2}
            error = np.where(np.array(names) == OVERALL, *ERROR[k])
            rows |= {bar: wide * error for bar, wide in BARS.items()}
            return pd.DataFrame(rows | {"by_answers": by_answers, "by_options": by_options})[
                COLUMNS
            ]

        ks = [*ERROR, *CHECKED]
        cases = [(m, k, s) for m in models.about.itertuples() for k in ks for s in range(seeds)]
        with ThreadPoolExecutor(THREADS) as threads:
            return pd.concat(threads.map(one, cases), ignore_index=True)


def usual_error(rows, column="score"):
    """The root mean square error by k and family. Every base of a family counts the same."""
    square = (rows[column] - rows.true_score) ** 2
    by_base = square.groupby([rows.k, rows.family, rows.base]).mean()
    return np.sqrt(by_base.groupby(["k", "family"]).mean())


def main():
    alone = Alone()
    pro_data.OUT.mkdir(parents=True, exist_ok=True)
    for folder in map(Path, sys.argv[1:] or tc.PAST):
        models = Models([folder])
        new = models.about.base[models.about.family == NEW].unique()
        if len(new):
            print(f"taken as new, with no relative among the public models: {', '.join(new)}")
        rows = alone.score(models)
        rows.to_parquet(pro_data.OUT / f"score_{folder.name}.parquet", index=False)
        whole = rows[rows.target == OVERALL]
        shown = {c: 100 * (whole[c] - whole.true_score).abs()
                 for c in ("score", "by_answers", "by_options")}  # fmt: skip
        shown |= {b.replace("half", "held"): shown["score"] <= 100 * whole[b] for b in BARS}
        print(f"{folder.name}: mean error in points, and how often the bars held")
        table = pd.DataFrame(shown).groupby([whole.base, whole.k]).mean().unstack()
        print(table.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
