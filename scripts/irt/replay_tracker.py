"""Replay the test runs with a question selection, and estimate every checkpoint with the tracker
and the paired estimate on the same questions

Every checkpoint has already answered every question, so asking a question = reading its answer

For each fold:
1. Train the tracker on the fold's past fine-tunes (currently with static's questions)
   (load_or_train, saved to learned/ and reused)
2. For every test run and seed (replay_one):
   - the selection picks every checkpoint's chosen and random_sample (cabench.question_selection)
   - using the same questions, per checkpoint:
        - tracker: the IRT estimate, the random check and the kernel regression
            (cabench.checkpoint_estimate), then the forest and the forest weighed against the random
            check (track.correct_rows)
        - paired estimate with the base guess and the irt guess (cabench.paired_estimate)
3. Look back and final are added later by adaptive_report.py

The random generator is seeded the same as in tracker.py, so static asks exactly tracker.py's
questions, and the picker's first part is the same random questions static asks

Run: uv run --group irt --group matrix python scripts/irt/replay_tracker.py <source> [option=value]
Options: selection=<selector> (see question_selection.SELECTIONS), k=200, seeds=3,
folds=all (or eg 0,1), check=0 (use check=1 when selection=static to check how far rows are from tracker)

Writes to results/irt/adaptive/estimate_results/:
- <source>_<selection>.parquet: tracker stages 1-4 and the truth, in fractions
- <source>_<selection>_past.parquet: the training rows, needed for stages 5-6
- <source>_<selection>_questions.parquet: every question each checkpoint was asked
- <source>_<selection>_paired.parquet: the paired estimate, both guesses, in points
"""

import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import tracker
from pro_data import OUT as TRACKER
from pro_data import PRO_SUBJECTS

from cabench.checkpoint_estimate import estimate_checkpoint
from cabench.paired_estimate import irt_guess, paired_rows
from cabench.question_selection import SELECTIONS
from cabench.track import OVERALL, correct_rows, run_problem

ADAPTIVE = TRACKER.parent / "adaptive"
OUT = ADAPTIVE / "estimate_results" # where the replays write
LEARNED = ADAPTIVE / "learned" # the trained trackers, loaded by every replay

KEY = ["fold", "run", "seed", "k", "step", "target"]  # row keys
SUBJECT_NAMES = np.array(list(PRO_SUBJECTS))  # subject number -> name
SKIP = "mmlu_pro"  # its the same as overall on MMLU-Pro alone so can skip this
PAIRED_COLUMNS = [
    "fold", "run", "seed", "step", "subject", "guess", "estimate", "se", "gained", "lost",
    "random_gained", "random_lost", "random_asked", "true_change",
]  # the _paired file's columns  # fmt: skip


def load_or_train(source, number, fold, k):
    """The tracker trained on one fold's past fine-tunes, reused if already trained

    Training is from tracker.learn: it learns the prior, runs tracker on every training pair 
    with static's selection, and fits the forest and error scales per target from how 
    wrong those estimates were

    Args:
        source: the source's name (eg "ladders_pro"), for the file name
        number: the fold's number
        fold: the fold (pro_data's fold dict)
        k: questions per checkpoint
    Returns:
        (prior, {k: {target: correction}}), as tracker.learn returns it
    """
    path = LEARNED / f"{source}_fold{number}_k{k}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(tracker.learn(fold, [k]), f)
    with open(path, "rb") as f:
        return pickle.load(f)


def replay_runs(fold, trained, selection, k, seeds):
    """Follow every test run of a fold with `selection` choosing the questions

    As tracker.follow, except that the selection picks the questions, so chosen questions can
    be different at every checkpoint

    Args:
        fold: the fold (pro_data's fold dict)
        trained: (prior, {k: corrections}) from load_or_train
        selection: a selection from cabench.question_selection
        k: questions per checkpoint
        seeds: how many seeds to repeat every run with

    Returns:
        (rows, questions, paired), three tables, one row per run, seed and checkpoint:
        - rows: per target, the tracker's estimates (`change`) and `true_change`, in fractions
        - questions: per asked question, its subject and part (chosen or random_sample)
        - paired: per subject and guess ("base" or "irt"), the paired estimate and
          `true_change`, in points
    """
    prior, corrections = trained
    strata, targets = tracker.prepare(fold)
    Y, bank = fold["Y"], fold["Y"][fold["bank"]]
    row_of = {name: i for i, name in enumerate(fold["names"])} # model name -> row in Y
    bases = {base for _, _, base, _ in fold["runs"]}
    problems = {b: run_problem(Y[row_of[b]], fold["context"], strata) for b in bases}
    n_subjects = strata.max() + 1

    def replay_one(job):
        (name, lineage, base, checkpoints), seed = job
        answers = Y[[row_of[c] for c in checkpoints]]  # checkpoints x questions
        y_base = Y[row_of[base]]
        truth = {t: (answers - y_base) @ w / w.sum() for t, w in targets.items()}

        # the change on random questions alone, as tracker.follow saves it
        rng = np.random.default_rng([seed, row_of[base], 1])
        plain = []
        for y in answers:
            plain.append(tracker.random_change(y, y_base.astype(float), k, strata, targets, rng))

        def ask(t, questions):
            """Checkpoint t's answers to `questions`"""
            return answers[t][questions]

        # every subject's true change at every checkpoint, for the _ground_truth selections only
        by_subject = np.zeros((len(answers), n_subjects))
        for t, a in enumerate(answers):
            for s in range(n_subjects):
                by_subject[t, s] = (a - y_base)[strata == s].mean()

        # the selection chooses the questions, with the generator tracker.follow gives questions()
        run = {
            "problem": problems[base], "prior": prior, "strata": strata, "targets": targets,
            "k": k, "n_checkpoints": len(answers),
            "rng": np.random.default_rng([seed, row_of[base]]), "ask": ask,
            "ground_truth": by_subject,
        }  # fmt: skip
        asked = selection(run)

        # every asked question: which checkpoint, which subject, chosen or random_sample
        questions = []
        for t, (chosen, random_sample) in enumerate(asked):
            for part, numbers in (("chosen", chosen), ("random_sample", random_sample)):
                questions.append(
                    pd.DataFrame({
                        "step": t, "question": numbers, "subject": SUBJECT_NAMES[strata[numbers]],
                        "part": part,
                    })
                )  # fmt: skip
        questions = pd.concat(questions, ignore_index=True).assign(run=name, seed=seed)

        # Run both estimators: tracker and paired estimate on the same questions
        parts, paired = [], []
        for t, (chosen, random_sample) in enumerate(asked): 
            # tracker stages: IRT estimate, random check and kernel regression
            rows = estimate_checkpoint(run, answers[t], chosen, random_sample, bank, y_base)
            parts.append(rows.assign(step=t))
            
            # paired estimator for both guesses
            guesses = {"base": None, "irt": irt_guess(run, answers[t], chosen)}
            for guess, p in guesses.items():
                one_guess = paired_rows(answers[t], y_base, chosen, random_sample, strata, targets, p)
                paired.append(one_guess.assign(step=t, guess=guess))

        # add the forest & weight it against random check
        rows = correct_rows(pd.concat(parts, ignore_index=True), corrections[k])

        # paired rows table clean up:
        paired = pd.concat(paired, ignore_index=True)
        # remove mmlu_pro row (same as overall)
        paired = paired[paired.target != SKIP].reset_index(drop=True) 
        # add true change 
        paired_truth = []
        for target, step in zip(paired.target, paired.step, strict=True):
            paired_truth.append(truth[target][step])
        paired = paired.assign(true_change=paired_truth)
        # convert to points
        for column in ["estimate", "se", "true_change"]:
            paired[column] = 100 * paired[column]
        # rename target to subject
        paired = paired.rename(columns={"target": "subject"}).assign(run=name, seed=seed)

        # the same extra columns as tracker.follow
        overall = dict(enumerate(rows[rows.target == OVERALL].learned))
        rows = rows.assign(alone=rows.change, alone_overall=rows.step.map(overall))
        true_change, plain_change, checkpoint = [], [], []
        for target, step in zip(rows.target, rows.step, strict=True):
            true_change.append(truth[target][step])
            plain_change.append(plain[step][target])
            checkpoint.append(checkpoints[step])
        rows = rows.assign(true_change=true_change, random=plain_change, checkpoint=checkpoint)
        rows = rows.assign(run=name, lineage=str(lineage), base=base, k=k, seed=seed)
        return rows, questions, paired

    jobs = []
    for run in fold["runs"]:
        for seed in range(seeds):
            jobs.append((run, seed))
    
    with ThreadPoolExecutor(tracker.THREADS) as threads:
        results = list(threads.map(replay_one, jobs)) # run replay_one on each job
    all_rows, all_questions, all_paired = [], [], []

    for rows, questions, paired in results:
        all_rows.append(rows)
        all_questions.append(questions)
        all_paired.append(paired)
    return (
        pd.concat(all_rows, ignore_index=True),
        pd.concat(all_questions, ignore_index=True),
        pd.concat(all_paired, ignore_index=True),
    )


def compare_with_tracker(rows, source):
    """Print how far replayed rows are from tracker.py's saved rows of the same runs

    Args:
        rows: replay_runs' rows
        source: the source's name
    Returns:
        The largest absolute difference over every numeric column (0 if they are the same)
    """
    saved = pd.read_parquet(TRACKER / f"{source}.parquet")
    both = rows.merge(saved, on=KEY, suffixes=("", "_saved"))
    print(f"\ncheck against tracker.py's {source}.parquet: {len(both)} of {len(rows)} rows matched")
    gaps = {}
    for column in rows.columns:
        if column not in KEY and pd.api.types.is_numeric_dtype(rows[column]):
            gaps[column] = (both[column] - both[f"{column}_saved"]).abs().max()
    gaps = pd.Series(gaps)
    print("largest difference per column:")
    print(gaps.to_string())
    return gaps.max()


def main():
    source, *options = sys.argv[1:]
    o = {"selection": "static", "k": "200", "seeds": "3", "folds": "all", "check": "0"}
    for option in options:
        name, value = option.split("=")
        o[name] = value

    # selection name becomes the function
    selection, k, seeds = SELECTIONS[o["selection"]], int(o["k"]), int(o["seeds"])
    # None means dont filter the folds
    wanted_folds = None if o["folds"] == "all" else {int(f) for f in o["folds"].split(",")}

    # tracker rows, training rows, questions, paired estimate
    parts, past, asked, paired = [], [], [], [] 
    for number, fold in enumerate(tracker.folds_of(source)):
        if wanted_folds is not None and number not in wanted_folds:
            continue
        trained = load_or_train(source, number, fold, k) # get the tracker trained on this fold

        # training rows that each target's corrections were fitted on
        for correction in trained[1][k].values():
            past.append(correction["past"].assign(fold=number))

        # replay every test run in the fold
        rows, questions, fold_paired = replay_runs(fold, trained, selection, k, seeds)
        
        parts.append(rows.assign(fold=number))
        asked.append(questions.assign(fold=number))
        paired.append(fold_paired.assign(fold=number))

        new = rows[rows.target == OVERALL]
        error = (new.change - new.true_change).abs().mean() * 100
        print(f"{source}, {o['selection']}: fold {number} done, overall error {error:.2f} points")
    rows = pd.concat(parts, ignore_index=True)

    # write files
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{source}_{o['selection']}"
    rows.to_parquet(OUT / f"{name}.parquet", index=False)
    pd.concat(past).to_parquet(OUT / f"{name}_past.parquet", index=False)
    pd.concat(asked, ignore_index=True).to_parquet(OUT / f"{name}_questions.parquet", index=False)
    paired = pd.concat(paired, ignore_index=True)[PAIRED_COLUMNS]
    paired.to_parquet(OUT / f"{name}_paired.parquet", index=False)
    if o["check"] == "1":
        compare_with_tracker(rows, source)


if __name__ == "__main__":
    main()
