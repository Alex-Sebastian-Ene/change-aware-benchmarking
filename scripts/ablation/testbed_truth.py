"""Ground truth of the ablation test bed: every variant's true change, from its scored answers
(CPU).

    python scripts/ablation/testbed_truth.py --config configs/ablation/testbed.yaml \
        --results /scratch/$USER/testbed/results --out /scratch/$USER/testbed/package

Reads what testbed_score.py wrote, after checking that each model's variant.json is the
planned model scored on whole sets (the same variant id and base commit, no --limit), and
writes into --out:
- variants.csv: every scored variant (and each base model as stage 0, with its name as its
  variant_id) with its recipe, id, parent, units zeroed and accuracy on each set;
- truth.csv: each variant against its base model and against its parent (the stage before;
  for stage 1 that is the base model), on the same questions: n, both accuracies, the change
  with a 95% interval, the share of answers that changed, McNemar's exact p and the
  Benjamini-Hochberg q over one comparison's subjects (cabench.change);
- responses_<set>.npz: the answer matrix, models by questions: `correct` and `pred` (int8),
  `models` and `questions`;
- excluded.csv: questions left out of every model's answers, with why;
- README.md: what the package holds and how to use it (testbed_package_README.md, with tables
  of the ladders and of how big their true changes are filled in);
- mmlu_efficbench_items.csv, with --mmlu-map: our MMLU question ids against efficbench's item
  ids (efficbench_map.py), whose order differs.
MMLU-Pro leaves out the 1,807 questions that picked targeted units (scoring already did),
and both sets leave out every question that copies one of those 1,807
(cabench.finetune.overlapping, copies): the targeted units were chosen on them, so a copy is
not held out either (210 of MMLU-Pro's other 10,225 questions, 32 of them word for word, and
1,164 of MMLU's 14,042). It also prints each ladder's change from the base model per stage,
on all of each set, to choose or check doses.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cabench.ablation_scoring import TARGETING_CSV, load_mmlu_pro
from cabench.change import bh_q, paired
from cabench.evaluation import LOADERS
from cabench.finetune import overlapping
from cabench.testbed import plan_ladders, variants

SPAN_NAMES ={"all": "all layers", "first": "first half", "second": "second half"}
SET_NAMES = {"mmlu_pro": "MMLU-Pro", "mmlu": "MMLU"}


def copies(targets: pd.DataFrame, rows: pd.DataFrame, set_name: str) -> pd.DataFrame:
    """The questions of one set (rows: question_id, question, options) that copy a targeting
    question (targets: the same columns), as set, question_id and reason, sorted.

    Each of the set's questions is checked against the targeting questions (overlapping() with
    the set's questions as the items), so every question that copies one is found, repeats
    included, whatever order ties are met in. The other way round, overlapping() names one
    question per targeting question, and which one among equals changes with the run's hash
    order (1 Dec 2026: about 6 of 1,018 MMLU questions differed between two builds, and 141
    copies were missed)."""
    items = pd.DataFrame({"id": rows.question_id.astype(str).to_numpy(),
                          "question": rows.question.to_numpy(),
                          "options": [list(o) for o in rows.options]})
    found = overlapping(items, targets).sort_values("id")
    return pd.DataFrame({"set": set_name, "question_id": found.id.to_numpy(),
                         "reason": ("copies a targeting question (" + found.reason
                                    + ")").to_numpy()})


def targeting_questions() -> pd.DataFrame:
    """The MMLU-Pro questions the targeted units were chosen on: question_id, question and
    options."""
    ids = set(pd.read_csv(TARGETING_CSV).question_id.astype(str))
    test = load_mmlu_pro("test")
    tgt = test[test.question_id.astype(str).isin(ids)]
    return pd.DataFrame({"question_id": tgt.question_id.astype(str).to_numpy(),
                         "question": tgt.question.to_numpy(),
                         "options": [list(o) for o in tgt.options]})


def left_out(sets: list[str]) -> pd.DataFrame:
    """Questions left out of every model's answers, with why: the MMLU-Pro questions the
    targeted units were chosen on (scoring already left them out), and every MMLU-Pro or MMLU
    question that copies one of them, since a copy is not held out either."""
    parts = []
    targets = targeting_questions() if {"mmlu_pro", "mmlu"} & set(sets) else None
    if "mmlu_pro" in sets:
        ids = pd.read_csv(TARGETING_CSV).question_id.astype(str)
        parts.append(pd.DataFrame({"set": "mmlu_pro", "question_id": ids,
                                   "reason": "used to choose the targeted neurons"}))
        held = LOADERS["mmlu_pro"]().rows
        held = held[~held.question_id.astype(str).isin(set(ids))]
        parts.append(copies(targets, held, "mmlu_pro"))
    if "mmlu" in sets:
        parts.append(copies(targets, LOADERS["mmlu"]().rows, "mmlu"))
    if not parts:
        return pd.DataFrame(columns=["set", "question_id", "reason"])
    return pd.concat(parts, ignore_index=True)


VARIANT_COLUMNS = ("variant_id", "name", "base", "ladder", "stage", "parent_id", "kind", "unit",
                   "seed", "target", "layers", "select", "dose", "n_units")


def variant_table(rows: list[dict], sets: list[str]) -> pd.DataFrame:
    """variants.csv: the columns in the README's order, seeds and unit counts as whole
    numbers (empty where there is none, not floats such as 400.0)."""
    df = pd.DataFrame(rows)
    order = [*VARIANT_COLUMNS, *(f"{s}_accuracy" for s in sets)]
    df = df.reindex(columns=[c for c in order if c in df.columns]
                    + [c for c in df.columns if c not in order])
    for c in ("seed", "n_units"):
        if c in df.columns:
            df[c] = df[c].astype("Int64")
    return df


def kind_label(kind: str, select) -> str:
    return f"`{kind}`" + (f", `{select}`" if isinstance(select, str) else "")


def contents(config: dict, table: pd.DataFrame, scored: pd.DataFrame, questions: dict) -> str:
    """The README's table of ladders: per base, kind and targeting rule, how many ladders,
    their doses and how many of their variants were scored."""
    lines = ["## Contents", "",
             "| Base | Kind | Ladders | Doses | Variants scored |", "|---|---|---|---|---|"]
    ladders = table.drop_duplicates("ladder")
    for (base, kind, select), g in ladders.groupby(["base", "kind", "select"], sort=False,
                                                     dropna=False):
        doses = sorted({tuple(table[table.ladder == lad].dose) for lad in g.ladder})
        shown = "; ".join(", ".join(f"{d:g}" for d in ds) for ds in doses)
        extra = ""
        if kind == "targeted_neuron":
            spans = " or ".join(SPAN_NAMES.get(s, s) for s in g.layers.unique())
            extra = f" ({g.target.nunique()} subjects; {spans})"
        elif kind == "band_neuron":
            extra = f" ({g.layers.nunique()} bands)"
        n = int(scored.ladder.isin(g.ladder).sum()) if len(scored) else 0
        lines.append(f"| {base} | {kind_label(kind, select)} | {len(g)}{extra} | {shown} | {n} |")
    lines += ["", "Questions per model: " + ", ".join(f"{s} {n:,}" for s, n in questions.items())
              + ". Base models: " + ", ".join(f"{k} (`{b['repo']}` at `{b['sha'][:12]}`)"
                                              for k, b in config["bases"].items()) + "."]
    return "\n".join(lines)


def change_rows(truth: pd.DataFrame, table: pd.DataFrame, s: str) -> list[str]:
    """Markdown rows: per base, kind (and targeting rule) and stage, the median true change on
    set s against the base model, in points, and how many variants changed significantly."""
    t = truth[(truth.set == s) & (truth.against == "base") & (truth.level == "set")]
    t = t.merge(table[["variant_id", "base", "kind", "select"]], on="variant_id")
    if t.empty:
        return []
    stages = sorted(t.stage.unique())
    lines = ["| Base | Kind | " + " | ".join(f"Stage {k}" for k in stages) + " |",
             "|---|---|" + "---|" * len(stages)]
    for (base, kind, select), g in t.groupby(["base", "kind", "select"], sort=False,
                                             dropna=False):
        cells = []
        for k in stages:
            st = g[g.stage == k]
            cells.append("" if st.empty else f"{100 * st.change.median():+.1f} "
                                             f"({int((st.q < 0.05).sum())}/{len(st)})")
        lines.append(f"| {base} | {kind_label(kind, select)} | " + " | ".join(cells) + " |")
    return lines


def rises(truth: pd.DataFrame, s: str) -> str:
    """How many ladders have a stage that scores higher on set s than the stage before."""
    t = truth[(truth.set == s) & (truth.against == "parent") & (truth.level == "set")
              & (truth.stage > 1)]
    if t.empty:
        return ""
    up = t[t.change > 0]
    if up.empty:
        return "Every ladder scores lower at each stage than at the stage before."
    return (f"In {up.ladder.nunique()} of {t.ladder.nunique()} ladders a stage scores higher "
            f"than the stage before, by up to {100 * up.change.max():.1f} points.")


def own_and_other(truth: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Per targeted variant, against the base model on MMLU-Pro: its change on its own subject
    (`own`) and its mean change on the other subjects (`other`)."""
    t = truth[(truth.set == "mmlu_pro") & (truth.against == "base") & (truth.level == "subject")]
    t = t.merge(table[["variant_id", "base", "kind", "select", "layers", "target"]],
                on="variant_id")
    t = t[t.kind == "targeted_neuron"]
    if t.empty:
        return pd.DataFrame()
    t = t.assign(own=t.subject == t.target)
    return (t.groupby(["base", "select", "layers", "target", "variant_id", "stage", "own"],
                      sort=False)
            .change.mean().unstack("own").rename(columns={True: "own", False: "other"})
            .reset_index())


def targeted_rows(per: pd.DataFrame) -> list[str]:
    """Markdown rows: per base, targeting rule, layers and stage, the median over subjects of a
    targeted ladder's change on its own subject and of its mean change on the others, and how
    many of the ladders hit their own subject harder (own_and_other's rows)."""
    stages = sorted(per.stage.unique())
    lines = ["| Base | Rule | Layers | " + " | ".join(f"Stage {k}" for k in stages) + " |",
             "|---|---|---|" + "---|" * len(stages)]
    for (base, select, layers), g in per.groupby(["base", "select", "layers"], sort=False):
        cells = []
        for k in stages:
            st = g[g.stage == k]
            cells.append("" if st.empty else f"{100 * st.own.median():+.1f} / "
                                             f"{100 * st.other.median():+.1f} "
                                             f"({int((st.own < st.other).sum())}/{len(st)})")
        lines.append(f"| {base} | `{select}` | {SPAN_NAMES.get(layers, layers)} | "
                     + " | ".join(cells) + " |")
    return lines


def targeted_misses(per: pd.DataFrame) -> str:
    """The targeted ladders that, at the last stage, hit the other subjects as hard as their
    own subject or harder (own_and_other's rows)."""
    k = int(per.stage.max())
    last = per[per.stage == k]
    miss = last[last.own >= last.other]
    if miss.empty:
        return f"At stage {k} every targeted ladder hits its own subject harder than the others."
    parts = [f"{base} `{select}` {SPAN_NAMES.get(layers, layers)}: " + ", ".join(sorted(g.target))
             for (base, select, layers), g in miss.groupby(["base", "select", "layers"],
                                                           sort=False)]
    return (f"At stage {k} these ladders hit the other subjects as hard as their own, or "
            "harder: " + "; ".join(parts) + ".")


def changes(truth: pd.DataFrame, table: pd.DataFrame, sets: list[str]) -> str:
    """The README's section on how big the true changes are (empty before any are scored)."""
    if truth.empty:
        return ""
    lines = ["## How big the changes are", "",
             "Median change in accuracy against the base model at each stage, in points; in "
             "brackets, how many of the stage's variants changed significantly (q < 0.05)."]
    for s in sets:
        rows = change_rows(truth, table, s)
        if rows:
            lines += ["", f"{SET_NAMES.get(s, s)}:", "", *rows]
            rise = rises(truth, s)
            if rise:
                lines += ["", rise]
    per = own_and_other(truth, table) if "mmlu_pro" in sets else pd.DataFrame()
    if len(per):
        lines += ["", "Targeted ladders on MMLU-Pro: median over the 14 subjects of the change on "
                  "the ladder's own subject / its mean change on the other 13, in points; in "
                  "brackets, how many of the ladders hit their own subject harder.", "",
                  *targeted_rows(per), "", targeted_misses(per)]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", default="mmlu_pro,mmlu")
    p.add_argument("--mmlu-map", type=Path, help="efficbench_map.py's output, to include")
    a = p.parse_args()

    config = yaml.safe_load(a.config.read_text())
    table = variants(plan_ladders(config), {k: b["sha"] for k, b in config["bases"].items()})
    sets = [s for s in a.sets.split(",")]
    subjects = {s: LOADERS[s]().rows.set_index("question_id").subject for s in sets}
    excluded = left_out(sets)
    skip = {s: set(g.question_id) for s, g in excluded.groupby("set")}
    print(f"left out: { {s: len(q) for s, q in skip.items()} }", flush=True)

    def load(name: str, s: str) -> pd.DataFrame | None:
        f = a.results / name / f"{s}.parquet"
        if not f.exists():
            return None
        df = pd.read_parquet(f, columns=["question_id", "pred", "correct"])
        df["question_id"] = df.question_id.astype(str)
        df = df[~df.question_id.isin(skip.get(s, set()))]
        return df.assign(subject=df.question_id.map(subjects[s]).to_numpy())

    def record(name: str, variant_id: str, sha: str) -> dict:
        """A model's variant.json, once it is checked to be the planned model scored on whole
        sets: answers of another recipe, base commit or --limit in a folder of the same name
        would otherwise be labelled with this one's."""
        path = a.results / name / "variant.json"
        if not path.exists():
            raise SystemExit(f"{a.results / name}: answers without a variant.json")
        info = json.loads(path.read_text())
        differ = [k for k, want in (("variant_id", variant_id), ("base_sha", sha))
                  if info.get(k) != want]
        differ += [f"{s} --limit" for s, v in info.get("sets", {}).items() if v.get("limit")]
        if differ:
            raise SystemExit(f"{a.results / name} holds other answers than planned "
                             f"({', '.join(differ)})")
        return info

    names = {v.variant_id: v.name for v in table.itertuples(index=False)}
    rows, truth, answers = [], [], {s: {} for s in sets}
    for base, spec in config["bases"].items():
        base_name = f"{base}-base"
        base_res = {s: load(base_name, s) for s in sets}
        if any(r is not None for r in base_res.values()):
            record(base_name, "base", spec["sha"])
        rows.append({"variant_id": base_name, "name": base_name, "base": base, "stage": 0,
                     **{f"{s}_accuracy": (None if base_res[s] is None
                                           else round(float(base_res[s].correct.mean()), 4))
                        for s in sets}})
        for s in sets:
            if base_res[s] is not None:
                answers[s][base_name] = base_res[s]
        for v in table[table.base == base].itertuples(index=False):
            res = {s: load(v.name, s) for s in sets}
            if all(r is None for r in res.values()):
                continue
            info = record(v.name, v.variant_id, spec["sha"])
            rows.append({**v._asdict(), "n_units": info.get("n_units"),
                         **{f"{s}_accuracy": (None if res[s] is None
                                               else round(float(res[s].correct.mean()), 4))
                            for s in sets}})
            parent = names.get(v.parent_id) if isinstance(v.parent_id, str) else base_name
            for s in sets:
                if res[s] is None:
                    continue
                answers[s][v.name] = res[s]
                for against, ref_name in (("base", base_name), ("parent", parent)):
                    ref = load(ref_name, s)
                    if ref is None:
                        continue
                    j = ref.merge(res[s], on="question_id", suffixes=("_ref", ""))
                    groups = [("set", "all", np.ones(len(j), bool))]
                    groups += [("subject", sub, (j.subject == sub).to_numpy())
                               for sub in sorted(j.subject.unique())]
                    for level, label, mask in groups:
                        k = j[mask]
                        truth.append({"variant_id": v.variant_id, "name": v.name,
                                      "ladder": v.ladder, "stage": v.stage, "set": s,
                                      "against": against, "reference": ref_name,
                                      "level": level, "subject": label,
                                      **paired(k.correct_ref.to_numpy(), k.correct.to_numpy(),
                                               k.pred_ref.to_numpy(), k.pred.to_numpy())})
    truth = pd.DataFrame(truth)
    if len(truth):
        truth["q"] = truth.groupby(["variant_id", "set", "against", "level"]).p.transform(bh_q)
    a.out.mkdir(parents=True, exist_ok=True)
    variants_df = variant_table(rows, sets)
    variants_df.to_csv(a.out / "variants.csv", index=False)
    truth.to_csv(a.out / "truth.csv", index=False)
    excluded.to_csv(a.out / "excluded.csv", index=False)
    for s, by_model in answers.items():
        if not by_model:
            continue
        models = sorted(by_model)
        questions = sorted(set.intersection(*(set(df.question_id) for df in by_model.values())))
        correct = np.stack([by_model[m].set_index("question_id").correct.loc[questions]
                            .to_numpy(np.int8) for m in models])
        pred = np.stack([by_model[m].set_index("question_id").pred.loc[questions]
                         .to_numpy(np.int8) for m in models])
        np.savez_compressed(a.out / f"responses_{s}.npz", correct=correct, pred=pred,
                            models=np.array(models), questions=np.array(questions))
    scored = variants_df[variants_df.stage > 0] if len(variants_df) else variants_df
    n_questions = {}
    for s, by_model in answers.items():
        if by_model:
            n_questions[s] = len(set.intersection(*(set(df.question_id)
                                                     for df in by_model.values())))
    if a.mmlu_map:
        shutil.copy(a.mmlu_map, a.out / "mmlu_efficbench_items.csv")
    template = Path(__file__).with_name("testbed_package_README.md").read_text(encoding="utf-8")
    readme = template.replace("<!-- contents -->", contents(config, table, scored, n_questions))
    readme = readme.replace("<!-- changes -->", changes(truth, table, sets))
    (a.out / "README.md").write_text(re.sub(r"\n{3,}", "\n\n", readme), encoding="utf-8")
    print(f"{len(rows)} models, {len(truth)} comparisons", flush=True)
    if len(truth):
        top = truth[(truth.against == "base") & (truth.level == "set")]
        show = top.pivot_table(index=["ladder", "stage"], columns="set",
                               values="change", aggfunc="first").mul(100).round(1)
        doses = table.set_index(["ladder", "stage"]).dose
        print(show.join(doses).to_string())


if __name__ == "__main__":
    main()
