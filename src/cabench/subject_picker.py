"""The subject picker: at every checkpoint, ask a first part of the questions, estimate every
subject's change from its answers, then send the rest to the subjects that look like they moved

Owners: A. Chitnis, A. Vijaykrishnan

picker_design runs the steps for every checkpoint; every other function is one step
The `run` dict is described in cabench.question_selection

Two signals say where the picked questions go:
- "size_memory": the larger of a subject's estimated change now (from the questions the signal 
  may read) and at the previous checkpoint (from all its questions)
- "ground_truth": the size of the subject's true change - the ceiling for the picker

The random check (sampling.difference_change) is only unbiased if the random sample's answers did
not decide which questions are in it. So the answers that decide where the picked questions go 
must not be in the random sample:
- First part "random": half of the even random sample moves to chosen (not used for correction) 
    and the signal reads that half
- First part "panel": the signal reads the panel, which is already chosen
- Picked V-optimal questions join chosen, not the random sample, so they need no split
"""

import numpy as np

from cabench.changespace import change_panel
from cabench.track import checkpoint_rows, questions

MAX_PICKED = 40  # at most this many picked questions per subject and checkpoint
FLOOR_PER_SUBJECT = 2  # random questions per subject that the panel's first part keeps
SIGNALS = ("size_memory", "ground_truth")
SECOND_PARTS = ("random", "vopt")


def first_parts(run, first_part):
    """Step 1: the first part of every checkpoint's questions

    The panel and the even random samples come from the same track.questions call 
    (with run["rng"]) as static_selection, so they are the same questions static asks

    Args:
        run: the run dict
        first_part: "random" for the even random sample (k / 2 per checkpoint), or "panel" for the
            V-optimality panel (k / 2, the same at every checkpoint) and a floor of
            FLOOR_PER_SUBJECT random questions per subject
    Returns:
        One (chosen, random_sample) per checkpoint
    """
    panel, samples = questions(
        run["problem"], run["prior"], run["strata"], run["targets"], run["k"],
        run["n_checkpoints"], run["rng"],
    )  # fmt: skip

    if first_part == "random": 
        return [(np.array([], dtype=int), sample) for sample in samples] # chosen is empty
    if first_part == "panel":
        # the even random sample is ordered so its first n questions are exactly FLOOR_PER_SUBJECT 
            # per subject
        n_floor = FLOOR_PER_SUBJECT * (run["strata"].max() + 1)
        # chosen is v optimal Qs, random_sample is 2 Qs per subject
        return [(panel, sample[:n_floor]) for sample in samples] 
    
    raise ValueError(f"first_part must be 'random' or 'panel', not {first_part!r}")


def split_for_signal(first_part, chosen, random_sample):
    """Step 1b, when the picked questions are random: make the signal's questions chosen ones

    The signal reads only chosen, so the random check never corrects with an answer that decided 
    the quotas. The even random sample's first half (half A) moves to chosen and its second half
    (half B) stays in random_sample 
    For panel_picked_random - no splitting needed since panel is already in chosen

    Args:
        first_part: "random" or "panel" (first_parts)
        chosen, random_sample: the checkpoint's first part (first_parts)
    Returns:
        (chosen, random_sample) after the split
    """
    if first_part == "panel":
        return chosen, random_sample
    half = len(random_sample) // 2
    # first half of random_sample goes in chosen, second half stays in random_sample
    return np.r_[chosen, random_sample[:half]].astype(int), random_sample[half:] 


def subject_names(run):
    """Returns every subject's target name, eg subject 2 -> "biology"

    The estimator returns one row per target ("overall", "biology", etc), while subjects are
    numbers (run["strata"]), so this is the lookup between the two

    Args:
        run: the run dict
    Returns:
        A list: entry s is subject s's target name
    """
    names = []
    for subject in range(run["strata"].max() + 1):
        in_subject = run["strata"] == subject # true on this subject's questions
        match = None
        for name, weight in run["targets"].items():
            if np.array_equal(weight > 0, in_subject): # counts exactly this subject's questions
                match = name
        if match is None:
            raise ValueError(f"no target weighs exactly the questions of subject {subject}")
        names.append(match)
    return names


def estimate_subjects(run, t, chosen, random_sample):
    """Steps 2 and 6: every subject's IRT estimate of its change at checkpoint t

    Only the asked questions' answers are read (through run["ask"]). Nothing is re-trained, the
    IRT model only estimates this checkpoint's shift in ability

    Args:
        run: the run dict
        t: the checkpoint's number
        chosen, random_sample: the questions whose answers are read
    Returns:
        One estimated change per subject (fractions, not points)
    """
    asked = np.r_[chosen, random_sample].astype(int)
    answers = np.full(len(run["strata"]), np.nan)
    answers[asked] = run["ask"](t, asked) # get answers for asked questions
    rows = checkpoint_rows( # run estimator
        run["problem"], run["prior"], [answers], chosen, [random_sample], run["targets"],
        run["strata"],
    )  # fmt: skip
    estimate = rows.set_index("target")["estimate"]
    return estimate[subject_names(run)].to_numpy()


def size_memory_signal(now, before):
    """Step 3: how much every subject looks like it moved, now or at the previous checkpoint

    Args:
        now: every subject's estimated change from the questions the signal may read
        before: every subject's estimated change at the previous checkpoint (all its questions),
            or None at the first checkpoint
    Returns:
        max(|now|, |before|) per subject, or |now| if there is no previous checkpoint
    """
    if before is None:
        return np.abs(now)
    return np.maximum(np.abs(now), np.abs(before))


def share_out(weights, total, caps):
    """Share `total` questions between subjects in proportion to their weights

    One question at a time goes to the subject with the largest weight per question it already
    has (weight / (count + 1), the D'Hondt rule), so the counts stay in proportion to the weights
    and always add up exactly. A subject at its cap gets no more, and its share goes on to the
    others. With all weights 0, the questions are spread evenly

    Args:
        weights: one number per subject: the signal - max(|now|, |before|),
             or |true change| for ground truth
        total: how many questions to share out
        caps: the most each subject may get
    Returns:
        Number of questions each subject gets
    """
    weights = np.asarray(weights, dtype=float) + 1e-12 # all-zero weights - spread evenly
    counts = np.zeros(len(weights), dtype=int)
    for _ in range(total):
        has_room = counts < caps
        if not has_room.any():
            break
        per_question = np.where(has_room, weights / (counts + 1), -np.inf)
        counts[np.argmax(per_question)] += 1
    return counts


def subject_quotas(signal, n_picked, available, strata):
    """Step 4: how many picked questions every subject gets

    Args:
        signal: one number per subject, at least 0 (step 3)
        n_picked: how many questions to pick at this checkpoint
        available: True for the questions not asked yet at this checkpoint
        strata: every question's subject as a number
    Returns:
        Number of questions each subject gets, in proportion to its signal, at most MAX_PICKED 
        and at most the questions it has left
    """
    left = np.bincount(strata[available], minlength=len(signal))
    return share_out(signal, n_picked, np.minimum(MAX_PICKED, left))


def pick_random(strata, quotas, available, rng):
    """Step 5, picked random: random questions inside every subject until quota is reached

    Args:
        strata: every question's subject, as a number
        quotas: how many questions to draw from every subject
        available: True for the questions that may be drawn (not asked yet)
        rng: the random generator
    Returns:
        The drawn question numbers, quotas[s] of them from subject s, without repeats
    """
    drawn = [np.array([], dtype=int)]
    for subject, quota in enumerate(quotas):
        # that subject's questions not asked yet
        free = np.flatnonzero(available & (strata == subject)) 
        drawn.append(rng.choice(free, size=quota, replace=False))
    return np.concatenate(drawn).astype(int)


def pick_vopt(run, quotas, available):
    """Step 5, picked V-optimal: inside every subject, the questions that best pin down its change
    Used by random_picked_vopt

    Using changespace.change_panel limited to one subject's available questions and aimed at that
    subject's change alone. Like the V-optimality panel, it judges questions by the base model's
    predicted chances of getting the question right

    Args:
        run: the run dict
        quotas: how many questions to pick in every subject
        available: True for the questions that may be picked (not asked yet)
    Returns:
        The picked question numbers, quotas[s] of them from subject s
    """
    names, strata = subject_names(run), run["strata"]
    picked = [np.array([], dtype=int)]
    for s, quota in enumerate(quotas):
        if quota == 0:
            continue
        candidates = np.flatnonzero(available & (strata == s)) # the subject's free questions
        subject = [run["targets"][names[s]]]
        picked.append(
            change_panel( # call V-optimality per subject
                run["problem"], run["prior"], quota, subject, strata, power=0.0,
                candidates=candidates,
            )
        )  # fmt: skip
    return np.concatenate(picked).astype(int)


def picker_design(run, first_part, second_part, signal):
    """Every checkpoint's questions: a first part, then the rest picked where subjects moved

    At every checkpoint: 
    Step 1 - ask the first part (for size_memory with picked random, split it so the signal 
        reads only one half - step 1b)
    Step 2-3 - see how much every subject moved
    Step 4 - share the rest of the k questions out between subjects 
    Step 5 -pick questions for each subject up to their quotas
    Step 6 - with the size_memory signal, estimate again on all k for the next checkpoint

    Args:
        run: the run dict. Reads run["ground_truth"] only if signal is "ground_truth"
        first_part: "random" or "panel" (first_parts)
        second_part: "random" (picked random, which join random_sample) or "vopt" (picked
            V-optimal, which join chosen)
        signal: "size_memory" or "ground_truth"
    Returns:
        One (chosen, random_sample) per checkpoint
            - k different questions within a checkpoint
            - picked questions may repeat across checkpoints
    """
    if second_part not in SECOND_PARTS or signal not in SIGNALS:
        raise ValueError(f"second_part must be in {SECOND_PARTS}, signal in {SIGNALS}")
    
    strata, before, asked = run["strata"], None, []

    # t = checkpoint number
    for t, (chosen, random_sample) in enumerate(first_parts(run, first_part)):

        # steps 2-3: how much every subject looks like it moved
        if signal == "ground_truth":
            weights = np.abs(run["ground_truth"][t])
        else:
            seen = random_sample # the random answers the signal may read
            if second_part == "random":
                # step 1b
                # first half of random_sample goes in chosen, second half stays in random_sample
                chosen, random_sample = split_for_signal(first_part, chosen, random_sample)
                seen = np.array([], dtype=int) # cause half A is read from chosen instead
            # subject weights based on current and past checkpoint estimates
            weights = size_memory_signal(estimate_subjects(run, t, chosen, seen), before)

        # step 4: how many picked questions every subject gets
        available = np.ones(len(strata), dtype=bool)
        available[np.r_[chosen, random_sample].astype(int)] = False # ones already asked get false
        n_picked = run["k"] - len(chosen) - len(random_sample) # num of questions left
        quotas = subject_quotas(weights, n_picked, available, strata) # quota of each subject

        # step 5: pick them inside the subjects
        if second_part == "random":
            random_sample = np.r_[random_sample, pick_random(strata, quotas, available, run["rng"])]
        else:
            chosen = np.r_[chosen, pick_vopt(run, quotas, available)]
        chosen, random_sample = chosen.astype(int), random_sample.astype(int)

        # step 6: this checkpoint's change on all its questions is the next one's memory
        if signal == "size_memory":
            before = estimate_subjects(run, t, chosen, random_sample)
        
        asked.append((chosen, random_sample))

    return asked
