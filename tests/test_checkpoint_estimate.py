import numpy as np
import pandas as pd

from cabench.checkpoint_estimate import estimate_checkpoint
from cabench.question_selection import random_picked_random, static_selection
from cabench.regression import add_regression
from cabench.track import checkpoint_rows


def test_one_checkpoint_at_a_time_gives_the_trackers_rows(small_run):
    run, base, checkpoints, bank = small_run
    asked = static_selection({**run, "rng": np.random.default_rng(0)})
    panel = asked[0][0]
    samples = []
    for _, sample in asked:
        samples.append(sample)
    setup = run["targets"], run["strata"]
    whole = checkpoint_rows(run["problem"], run["prior"], checkpoints, panel, samples, *setup)
    whole = add_regression(whole, bank, base, checkpoints, panel, samples, run["targets"])
    parts = []
    for t, (chosen, random_sample) in enumerate(asked):
        rows = estimate_checkpoint(run, checkpoints[t], chosen, random_sample, bank, base)
        parts.append(rows.assign(step=t))
    pd.testing.assert_frame_equal(pd.concat(parts, ignore_index=True), whole)


def test_only_the_asked_answers_are_read(small_run):
    """In the replays every checkpoint answered every question, so reading one it was not asked
    would be cheating. The picker's questions change between checkpoints, unlike static's."""
    run, base, checkpoints, bank = small_run
    asked = random_picked_random({**run, "rng": np.random.default_rng(0)})
    for t, (chosen, random_sample) in enumerate(asked):
        scrambled = 1 - checkpoints[t]  # every answer flipped...
        questions = np.r_[chosen, random_sample]
        scrambled[questions] = checkpoints[t][questions]  # ...except the asked ones
        rows = estimate_checkpoint(run, checkpoints[t], chosen, random_sample, bank, base)
        same = estimate_checkpoint(run, scrambled, chosen, random_sample, bank, base)
        pd.testing.assert_frame_equal(rows, same)
