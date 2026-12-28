"""The tracker's estimate for one checkpoint at a time, whatever questions it was asked

Owners: A. Chitnis, A. Vijaykrishnan

Tracker's estimator (track.checkpoint_rows, regression.add_regression) estimates every checkpoint 
of a run at once, from one panel. Here it runs on one checkpoint, so every checkpoint can be asked
different questions (cabench.question_selection)
"""

from cabench.regression import add_regression
from cabench.track import checkpoint_rows


def estimate_checkpoint(run, answers, chosen, random_sample, bank, y_base):
    """The tracker's estimate for one checkpoint, before the learned correction

    It runs Tracker's track.checkpoint_rows (IRT estimate and random check) and
    regression.add_regression (kernel regression) on this one checkpoint

    Args:
        run: the run dict (see cabench.question_selection)
        answers: the checkpoint's answers to every question. Only the asked ones are read
        chosen, random_sample: the questions asked (arrays of question numbers)
        bank: answers of other, unrelated models to every question (for the kernel regression)
        y_base: the base model's answers to every question
    Returns:
        A table with one row per target, with step = 0 (the caller sets the real checkpoint number):
        - the IRT estimate (`estimate`, `se`)
        - the random check (`unbiased`, `unbiased_se`)
        - the kernel regression (`regression`) 
        - the inputs that the learned correction reads
    """
    problem, prior, strata, targets = run["problem"], run["prior"], run["strata"], run["targets"]
    rows = checkpoint_rows(problem, prior, [answers], chosen, [random_sample], targets, strata)
    return add_regression(rows, bank, y_base, [answers], chosen, [random_sample], targets)
