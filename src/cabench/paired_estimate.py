"""Paired estimator for one checkpoint: the share of answers gained minus the share lost
against the base

Owners: A. Chitnis, A. Vijaykrishnan

In every subject:
- chosen questions are counted exactly: answers gained - answers lost, against the base
- the rest (random_sample and the questions not asked) start from a guess, which is then corrected
  by how wrong the guess was, on average, using the subject's random_sample questions

Two guesses:
- base: nothing changed (the base's answers), so the correction is the mean flip on the random
  questions
- irt: the IRT model's prediction from the chosen questions (irt_guess)
"""

import numpy as np
import pandas as pd

from cabench.pairs import posterior
from cabench.sampling import difference_change


def irt_guess(run, answers, chosen):
    """The IRT model's chance of the checkpoint getting every question right, from chosen only

    This is same as `before` in track.checkpoint_rows

    Args:
        run: the run dict (see cabench.question_selection)
        answers: the checkpoint's answers to all questions. Only the chosen ones are read
        chosen: the chosen questions (array of question numbers)
    Returns:
        One number per question: the predicted chance of a right answer
    """
    problem = run["problem"]
    if problem.get("p_parent") is not None: # if base didn't answer all question
        raise ValueError("irt_guess needs a base that answered every question")
    chosen = np.asarray(chosen, dtype=int)
    return posterior(problem, chosen, run["prior"], problem["n_base"], answers[chosen])[2]


def paired_rows(answers, y_base, chosen, random_sample, strata, targets, guess=None):
    """Paired estimate of every target's change since the base, at one checkpoint

    Args:
        answers: the checkpoint's answers to every question. Only chosen and random_sample are read
        y_base: the base model's answers to every question
        chosen, random_sample: the questions asked (arrays of question numbers). Chosen ones are
            counted exactly, random_sample ones correct the guess for the rest
        strata: every question's subject (as a number)
        targets: {target name: weight of every question}
        guess: the predicted answers to the questions not chosen
            None: guess = base
            irt_guess: guess = irt
    Returns:
        A table with one row per target, in fractions:
        - `target`, `estimate`, `se`
        - `gained`, `lost`: flips on the target's asked questions
        - `random_gained`, `random_lost`, `random_asked`: flips on the target's random_sample 
            questions only & how many random_sample questions it had
    """
    chosen = np.asarray(chosen, dtype=int)
    random_sample = np.asarray(random_sample, dtype=int)
    asked = np.r_[chosen, random_sample] 

    y = np.full(len(y_base), np.nan)
    y[asked] = answers[asked] # checkpoint's answers on asked questions
    known = np.zeros(len(y_base), dtype=bool)
    known[chosen] = True # counted exactly, not corrected
    guess = y_base if guess is None else guess # base's ans if None, IRT guess otherwise

    # only asked questions counted here
    gained = (y_base == 0) & (y == 1)
    lost = (y_base == 1) & (y == 0)

    rows = []
    for target, weight in targets.items():
        estimate, se = difference_change(y, y_base, guess, known, random_sample, strata, weight)

        # for reporting
        mine = asked[weight[asked] > 0] # the target's asked questions
        mine_random = random_sample[weight[random_sample] > 0] # target's random_sample questions
        
        rows.append({
            "target": target, "estimate": estimate, "se": se,
            "gained": int(gained[mine].sum()), "lost": int(lost[mine].sum()),
            "random_gained": int(gained[mine_random].sum()),
            "random_lost": int(lost[mine_random].sum()), "random_asked": len(mine_random),
        })  # fmt: skip
    return pd.DataFrame(rows)
