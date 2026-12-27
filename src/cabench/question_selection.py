"""Which questions each checkpoint is asked 

Owners: A. Chitnis, A. Vijaykrishnan

A selection returns one (chosen, random_sample) pair of question numbers per checkpoint
Both go into the IRT estimate. In the random check (sampling.difference_change):

- chosen: any picked questions (eg: random or V-optimality panel). Other questions are 
    predicted from them
- random_sample: random questions that correct those predictions, so their answers must not 
    decide which questions they are

Every selection takes the same `run` dict built by scripts/irt/replay_tracker.py:
- problem: the base's IRT setup (track.run_problem) - everything the IRT model needs to predict a
  checkpoint's answers from the base's
- prior: how far abilities usually shift in fine-tuning, learned from past fine-tunes
- strata: every question's subject, as a number
- targets: {target name: weight of every question}: a subject's target is 1 on its own questions
  and 0 elsewhere. the whole score's is 1 on every question
- k: questions per checkpoint(200)
- n_checkpoints: how many checkpoints the run has
- rng: the run's random generator
- ask(t, questions): checkpoint t's answers to those questions - only way the selection sees answers
- ground_truth: the true change of every subject at every checkpoint since the base (checkpoints x
  subjects, fractions). Only the _ground_truth selections read it
"""

import numpy as np

from cabench.sampling import audit_order
from cabench.subject_picker import picker_design
from cabench.track import questions


def static_selection(run):
    """Static system: half the questions chosen once (v optimal), half new random ones at every checkpoint

    Args:
        run: the run dict (see the module docstring)
    Returns:
        One (chosen, random_sample) per checkpoint
            `chosen` is the V-optimality panel (k/2 questions)
            `random_sample` is the stratified random questions per checkpoint (k/2 questions)
    """
    panel, samples = questions(
        run["problem"], run["prior"], run["strata"], run["targets"], run["k"],
        run["n_checkpoints"], run["rng"],
    )  # fmt: skip
    return [(panel, sample) for sample in samples]


def random_selection(run):
    """The control: only random questions, nothing chosen on purpose

    Args:
        run: the run dict 
    Returns:
        One (chosen, random_sample) per checkpoint. `chosen` is empty. `random_sample` is k new
        random questions, the same number in every subject (as the tracker's own random half)
    """
    k, n = run["k"], run["n_checkpoints"]
    everything = np.ones(len(run["strata"]), dtype=bool)
    order = audit_order(run["strata"], everything, run["rng"], n * k, power=0.0)
    if len(order) < n * k:
        raise ValueError(f"{n} checkpoints of {k} new random questions need more questions")
    nothing = np.array([], dtype=int)
    return [(nothing, order[t * k : (t + 1) * k]) for t in range(n)]


# The subject picker's selections
# Each takes the run dict and returns one (chosen, random_sample) per checkpoint

def random_picked_random(run):
    """
    First half (k/2): evenly split random sample. Half of these are used by subject picker,
        other half goes to random_sample
    Second half (k/2): random questions in the selected subjects
    """
    return picker_design(run, "random", "random", "size_memory")


def random_picked_vopt(run):
    """
    First half (k/2): evenly split random sample
    Second half (k/2): V-optimal questions in selected subjects
    """
    return picker_design(run, "random", "vopt", "size_memory")


def panel_picked_random(run):
    """
    First half (k/2): the V-optimality panel
    Second half (k/2): 2 random questions per subject (the floor), then random questions in the
        selected subjects
    """
    return picker_design(run, "panel", "random", "size_memory")

# The ground-truth versions send the picked questions to where the subjects truly moved, 
# so they show the most any real signal could gain: the ceiling for the picker

def random_picked_random_ground_truth(run):
    """random_picked_random, with the picked questions where the subjects truly moved"""
    return picker_design(run, "random", "random", "ground_truth")


def random_picked_vopt_ground_truth(run):
    """random_picked_vopt, with the picked questions where the subjects truly moved"""
    return picker_design(run, "random", "vopt", "ground_truth")


def panel_picked_random_ground_truth(run):
    """panel_picked_random, with the picked questions where the subjects truly moved"""
    return picker_design(run, "panel", "random", "ground_truth")


SELECTIONS = {
    "static": static_selection,
    "random": random_selection,
    "random_picked_random": random_picked_random,
    "random_picked_vopt": random_picked_vopt,
    "panel_picked_random": panel_picked_random,
    "random_picked_random_ground_truth": random_picked_random_ground_truth,
    "random_picked_vopt_ground_truth": random_picked_vopt_ground_truth,
    "panel_picked_random_ground_truth": panel_picked_random_ground_truth,
}
