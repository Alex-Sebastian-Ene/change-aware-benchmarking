"""Publication-style figures of the fine-tune evaluation (matplotlib), from the JSON tables that
`eval_report.py --json` writes (models.json, changes.json, checks.json).

    python scripts/finetune/eval_figures.py --report <folder with the JSON tables> \
        --out results/figures/finetune

Each figure is saved as a vector PDF (editable text) and a 300 dpi PNG, sized for a
double-column page (7 in wide) or a single column (3.4 in), with no titles or captions in the
figure. The captions go to captions.md beside them, with the date of the data:
1. medicine_over_training: change from base at each checkpoint, per health run;
2. mmlu_pro_subjects: change by MMLU-Pro subject at the last checkpoint;
3. medmcqa_specialties: change by MedMCQA specialty at the last checkpoint, both formats;
4. exam_vs_training: exam-format against training-format change, per run and set;
5. mmlu_subcategories: change by MMLU subcategory at the last checkpoint;
6. maths_run: the maths run's accuracy over training;
7. ablation_dose: MMLU-Pro change against the share of units zeroed;
8. scoring_checks: base models against the leaderboard, and the worked-example reuse check.
A panel whose models are not scored yet says "not scored yet"; with --drop-pending such
runs are left out instead and each figure is sized to the runs that remain.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RUNS = [
    ("qwen2.5-7b-health-medmcqa", "Qwen2.5-7B", "qwen2.5-7b-base"),
    ("qwen2.5-1.5b-health-medmcqa", "Qwen2.5-1.5B", "qwen2.5-1.5b-base"),
    ("smollm2-1.7b-health-medmcqa", "SmolLM2-1.7B", "smollm2-1.7b-base"),
    ("qwen2.5-0.5b-health-medmcqa", "Qwen2.5-0.5B", "qwen2.5-0.5b-base"),
    ("qwen2.5-1.5b-maths-metamathqa", "Qwen2.5-1.5B (maths)", "qwen2.5-1.5b-base"),
]
HEALTH = RUNS[:4]
PRO_SUBJECTS = ["health", "biology", "psychology", "chemistry", "physics", "math", "engineering",
                "computer science", "economics", "business", "law", "history", "philosophy",
                "other"]
MMLU_GROUPS = ["health", "biology", "psychology", "chemistry", "physics", "math", "engineering",
               "computer science", "economics", "business", "law", "history", "philosophy",
               "politics", "geography", "culture", "other"]
SHORT = {"computer science": "Comp. sci.", "engineering": "Engineering", "psychology": "Psychology",
         "philosophy": "Philosophy"}
# Okabe-Ito, safe for colour-blind readers.
BLACK, ORANGE, SKY, GREEN, BLUE, VERMILLION, PURPLE = ("#000000", "#E69F00", "#56B4E9", "#009E73",
                                                       "#0072B2", "#D55E00", "#CC79A7")
GREY = "#7a7a7a"
RUN_COLOR = {"qwen2.5-7b-health-medmcqa": BLUE, "qwen2.5-1.5b-health-medmcqa": VERMILLION,
             "smollm2-1.7b-health-medmcqa": GREEN, "qwen2.5-0.5b-health-medmcqa": ORANGE,
             "qwen2.5-1.5b-maths-metamathqa": PURPLE}
DELTA = "\u0394 accuracy vs. base (pp)"
FULL, HALF = 7.0, 3.4  # inches: double and single column
OPTIONS = {"drop_pending": False}  # --drop-pending: leave out runs not scored yet

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 4, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.2,
    "lines.markersize": 3, "legend.frameon": False, "legend.handlelength": 2.2,
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
})


class Results:
    """The report's tables, indexed by (model, set, format, level, name)."""

    def __init__(self, folder: Path):
        def load(name):
            return pd.DataFrame(json.loads((folder / f"{name}.json").read_text())["rows"])

        self.changes, self.models, self.checks = load("changes"), load("models"), load("checks")
        self.index = {(r.model, r.set, r.format, r.level, r.name): r
                      for r in self.changes.itertuples(index=False)}
        meta = json.loads((folder / "changes.json").read_text())["meta"]
        self.made = next((m["value"] for m in meta if m["label"] == "Made"), "")

    def get(self, model, set_, fmt, level, name):
        return self.index.get((model, set_, fmt, level, name))

    def checkpoints(self, run: str) -> list:
        m = self.models[self.models.run == run].dropna(subset=["step"])
        return list(m.assign(step=m.step.astype(int)).sort_values("step").itertuples(index=False))

    def last(self, run: str):
        ckpts = self.checkpoints(run)
        return ckpts[-1] if ckpts and ckpts[-1].step > 1500 else None


def letter(ax, text: str) -> None:
    ax.text(-0.02, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            fontweight="bold")


def pending(ax) -> None:
    """Mark a panel as waiting for results. Turning its axis off, rather than clearing its
    ticks, leaves the ticks of panels that share an axis with it alone."""
    ax.text(0.5, 0.5, "not scored yet", transform=ax.transAxes, ha="center", va="center",
            color=GREY, fontsize=7, style="italic")
    ax.set_axis_off()


TITLES = {
    "fig1_medicine_over_training": "Accuracy change during medical fine-tuning",
    "fig2_mmlu_pro_subjects": "MMLU-Pro accuracy change by subject (last checkpoint)",
    "fig3_medmcqa_specialties": "MedMCQA accuracy change by specialty (last checkpoint)",
    "fig4_exam_vs_training": "Exam vs. training-format accuracy change (last checkpoint)",
    "fig5_mmlu_subcategories": "MMLU accuracy change by subcategory (last checkpoint)",
    "fig6_maths_run": "Maths fine-tune: accuracy over training",
    "fig7_ablation_dose": "Ablation: MMLU-Pro accuracy change vs. units zeroed",
    "fig8_scoring_checks": "Scoring checks",
    "fig9_ablation_subjects": "Ablation: MMLU-Pro accuracy change by subject",
    "fig10_ablation_specificity": "Ablation: health vs. other subjects",
    "fig11_ablation_churn": "Ablation: answers changed vs. accuracy change",
}
# The separate ablation set (--ablation) reuses the same titles.
ABLATION_SET = {"ablation_1_dose": "fig7_ablation_dose",
                "ablation_2_subjects": "fig9_ablation_subjects",
                "ablation_3_specificity": "fig10_ablation_specificity",
                "ablation_4_churn": "fig11_ablation_churn"}
TITLES.update({k: TITLES[v] for k, v in ABLATION_SET.items()})


def save(fig, out: Path, name: str) -> None:
    """Save with the figure's title placed above everything drawn, legends included, and
    aligned with the left edge of the drawing."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    fig.text(box.x0 / w, box.y1 / h + 0.06 / h, TITLES[name], ha="left", va="bottom",
             fontsize=10, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {name}")


def signed(v: float) -> str:
    return f"{v:+.1f}".replace("-", "\u2212")


def fig_over_training(res: Results, out: Path) -> None:
    series = [("MedMCQA, training format", "medmcqa", "training", "group", "trained specialties",
               GREEN, "-"),
              ("MedMCQA, exam", "medmcqa", "exam", "group", "trained specialties", GREEN, "--"),
              ("MedQA, training format", "medqa", "training", "set", "all", BLUE, "-"),
              ("MedQA, exam", "medqa", "exam", "set", "all", BLUE, "--"),
              ("MMLU-Pro, exam", "mmlu_pro", "exam", "set", "all", BLACK, ":")]
    def scored(run):  # only checkpoints with results so far
        return [c for c in res.checkpoints(run)
                if any(res.get(c.model, *spec[1:5]) is not None for spec in series)]

    runs = [r for r in HEALTH if scored(r[0])] if OPTIONS["drop_pending"] else HEALTH
    if not runs:
        return
    fig, axes, ncols = panels(len(runs), {1: (4.8, 3.1), 2: (FULL, 2.9)}, (FULL, 4.3),
                              sharey=True)
    for k, (ax, (run, label, _)) in enumerate(zip(axes, runs, strict=False)):
        if len(runs) > 1:
            letter(ax, "abcd"[k])
        ax.set_title(label)
        ckpts = scored(run)
        if not ckpts:
            pending(ax)
            continue
        for _, s, f, lv, nm, color, ls in series:
            pts = [(i + 1, res.get(c.model, s, f, lv, nm)) for i, c in enumerate(ckpts)]
            pts = [(i, r) for i, r in pts if r is not None]
            if not pts:
                continue
            x = [0] + [i for i, _ in pts]
            ax.plot(x, [0.0] + [r.change_pts for _, r in pts], ls=ls, color=color, marker="o")
            ax.fill_between(x, [0.0] + [r.low_pts for _, r in pts],
                            [0.0] + [r.high_pts for _, r in pts], color=color, alpha=0.12, lw=0)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(range(len(ckpts) + 1), ["base"] + [str(c.step) for c in ckpts])
        ax.set_xlim(-0.25, len(ckpts) + 0.25)
        if k >= len(runs) - ncols:
            ax.set_xlabel("Training step")
        if k % ncols == 0:
            ax.set_ylabel(DELTA)
    handles = [Line2D([], [], color=c, ls=ls, marker="o", label=n) for n, *_, c, ls in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=5 if len(runs) > 1 else 2)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, out, "fig1_medicine_over_training")


def panels(n: int, sizes: dict, big: tuple, **kw):
    """n panels: one, a row of two, or a 2x2 grid (a fourth, unused cell is hidden); returns
    the figure, the axes in order and the number of columns."""
    rows, cols = (1, 1) if n == 1 else (1, 2) if n == 2 else (2, 2)
    fig, grid = plt.subplots(rows, cols, figsize=sizes.get(n, big), squeeze=False, **kw)
    axes = list(grid.flat)
    for ax in axes[n:]:
        ax.set_axis_off()
    return fig, axes[:n], cols


def last_grid(res, runs, set_, fmt, cols):
    """Change and q at each run's last checkpoint: overall, then each column."""
    vals = np.full((len(runs), len(cols) + 1), np.nan)
    qs = np.ones_like(vals)
    level = "subject" if set_ == "mmlu_pro" else "group"
    for i, (run, _, _) in enumerate(runs):
        last = res.last(run)
        if last is None:
            continue
        for j, (lv, nm) in enumerate([("set", "all")] + [(level, c) for c in cols]):
            r = res.get(last.model, set_, fmt, lv, nm)
            if r is not None:
                vals[i, j], qs[i, j] = r.change_pts, r.q
    return vals, qs


def fig_heatmap(res, out, set_, cols, name, height):
    vals, qs = last_grid(res, RUNS, set_, "exam", cols)
    runs = RUNS
    if OPTIONS["drop_pending"]:
        keep = np.isfinite(vals).any(axis=1)
        if not keep.any():
            print(f"skipped {name}: nothing scored yet")
            return
        vals, qs, runs = vals[keep], qs[keep], [r for r, k in zip(RUNS, keep, strict=True) if k]
        height = 0.9 + 0.3 * len(runs)
    fig, ax = plt.subplots(figsize=(FULL, height))
    draw_heat(fig, ax, vals, qs, [lab for _, lab, _ in runs],
              ["All"] + [SHORT.get(c, c.capitalize()) for c in cols])
    save(fig, out, name)


def draw_heat(fig, ax, vals, qs, row_labels, col_labels) -> None:
    """A diverging heatmap of changes, each cell labelled, bold where q < 0.05, with the
    "All" column set off by a gap and a colour bar."""
    limit = max(3.0, float(np.ceil(np.nanmax(np.abs(vals))))) if np.isfinite(vals).any() else 3.0
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#f2f2f2")
    img = ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, aspect="auto",
                    norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "\u2013", ha="center", va="center", color=GREY, fontsize=6.5)
                continue
            ax.text(j, i, signed(v), ha="center", va="center", fontsize=6.5,
                    fontweight="bold" if qs[i, j] < 0.05 else "normal",
                    color="white" if abs(v) > 0.6 * limit else BLACK)
    ax.axvline(0.5, color="white", lw=2)
    cb = fig.colorbar(img, ax=ax, fraction=0.03, pad=0.015)
    cb.set_label(DELTA)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)


def fig_specialties(res: Results, out: Path) -> None:
    order = None
    for run, _, _ in HEALTH:
        last = res.last(run)
        if last is not None:
            rows = res.changes[(res.changes.model == last.model) & (res.changes.set == "medmcqa")
                               & (res.changes.format == "training")
                               & (res.changes.level == "subject") & (res.changes.n >= 30)]
            if len(rows):
                order = list(rows.sort_values("change_pts").name)
                break
    runs = [r for r in HEALTH if res.last(r[0]) is not None] if OPTIONS["drop_pending"] else HEALTH
    if not runs:
        return
    fig, axes, ncols = panels(len(runs), {1: (4.6, 4.2), 2: (FULL, 3.9)}, (FULL, 6.4),
                              sharex=True)
    for k, (ax, (run, label, _)) in enumerate(zip(axes, runs, strict=False)):
        if len(runs) > 1:
            letter(ax, "abcd"[k])
        ax.set_title(label)
        last = res.last(run)
        if last is None or order is None:
            pending(ax)
            continue
        for j, sp in enumerate(order):
            for fmt, dy, color, marker, face in (("training", -0.16, GREEN, "o", GREEN),
                                                 ("exam", 0.16, BLUE, "D", "white")):
                r = res.get(last.model, "medmcqa", fmt, "subject", sp)
                if r is not None:
                    ax.plot([r.low_pts, r.high_pts], [j + dy] * 2, color=color, lw=0.9)
                    ax.plot(r.change_pts, j + dy, marker=marker, ms=3.5, mfc=face, mec=color,
                            mew=0.9, ls="none")
        ax.set_yticks(range(len(order)), [sp + ("\u2020" if sp == "Dental" else "")
                                          for sp in order])
        ax.axvline(0, color=GREY, lw=0.6)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.grid(axis="y", visible=False)
        if k >= len(runs) - ncols:
            ax.set_xlabel(DELTA)
    handles = [Line2D([], [], color=GREEN, marker="o", ms=4, lw=0.9, label="training format"),
               Line2D([], [], color=BLUE, marker="D", mfc="white", ms=4, lw=0.9, label="exam")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    save(fig, out, "fig3_medmcqa_specialties")


def fig_exam_vs_training(res: Results, out: Path) -> None:
    sets = [("MedMCQA", "medmcqa", "group", "trained specialties", "o"),
            ("MedMCQA Dental\u2020", "medmcqa", "group", "Dental (not trained)", "v"),
            ("MedQA", "medqa", "set", "all", "s"),
            ("MMLU-Pro health", "mmlu_pro", None, None, "D"),
            ("MMLU medical", "mmlu", "group", "MultiMedQA six", "^"),
            ("PubMedQA", "pubmedqa", "set", "all", "P")]
    fig, ax = plt.subplots(figsize=(HALF + 1.5, HALF))
    pts = []
    for run, _, _ in HEALTH:
        last = res.last(run)
        if last is None:
            continue
        for _, s, lv, nm, marker in sets:
            if s == "mmlu_pro":  # health as an exam is a subject; in the training format, the set
                e = res.get(last.model, s, "exam", "subject", "health")
                t = res.get(last.model, s, "training", "set", "all")
            else:
                e, t = res.get(last.model, s, "exam", lv, nm), res.get(last.model, s, "training",
                                                                         lv, nm)
            if e is not None and t is not None:
                pts.append((run, marker, e, t))
    if not pts:
        pending(ax)
    for run, marker, e, t in pts:
        c = RUN_COLOR[run]
        ax.errorbar(e.change_pts, t.change_pts,
                    xerr=[[e.change_pts - e.low_pts], [e.high_pts - e.change_pts]],
                    yerr=[[t.change_pts - t.low_pts], [t.high_pts - t.change_pts]],
                    fmt=marker, color=c, ms=4.5, mfc=c, mec="white", mew=0.5, ecolor=c,
                    elinewidth=0.7, alpha=0.9)
    lim = max([5.0] + [abs(v) for *_, e, t in pts
                       for v in (e.low_pts, e.high_pts, t.low_pts, t.high_pts)]) * 1.05
    ax.plot([-lim, lim], [-lim, lim], ls="--", color=GREY, lw=0.7)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
           xlabel="\u0394 accuracy, exam (pp)", ylabel="\u0394 accuracy, training format (pp)")
    run_handles = [Line2D([], [], color=RUN_COLOR[r], marker="o", ls="none", ms=4.5, label=lab)
                   for r, lab, _ in HEALTH if res.last(r) is not None]
    set_handles = [Line2D([], [], color=BLACK, marker=m, ls="none", ms=4.5, mfc="white",
                          label=n) for n, *_, m in sets]
    first = ax.legend(handles=run_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      title="Model", title_fontsize=7, alignment="left")
    ax.add_artist(first)
    ax.legend(handles=set_handles, loc="upper left", bbox_to_anchor=(1.02, 0.55),
              title="Question set", title_fontsize=7, alignment="left")
    save(fig, out, "fig4_exam_vs_training")


def fig_maths(res: Results, out: Path) -> None:
    series = [("GSM8K", "gsm8k", "generate", "set", "all", ORANGE),
              ("MMLU-Pro math", "mmlu_pro", "exam", "subject", "math", PURPLE),
              ("MMLU-Pro", "mmlu_pro", "exam", "set", "all", BLACK),
              ("MMLU", "mmlu", "exam", "set", "all", SKY)]
    ckpts = [c for c in res.checkpoints(RUNS[4][0])  # only checkpoints with results so far
             if any(res.get(c.model, *spec[1:5]) is not None for spec in series)]
    fig, ax = plt.subplots(figsize=(HALF, 2.5))
    if not ckpts:
        pending(ax)
    else:
        for name, s, f, lv, nm, color in series:
            pts = [(i + 1, res.get(c.model, s, f, lv, nm)) for i, c in enumerate(ckpts)]
            pts = [(i, r) for i, r in pts if r is not None]
            if pts:
                ax.plot([0] + [i for i, _ in pts], [pts[0][1].base_pct] + [r.pct for _, r in pts],
                        color=color, marker="o", label=name)
        ax.set_xticks(range(len(ckpts) + 1), ["base"] + [str(c.step) for c in ckpts])
        ax.set_xlabel("Training step")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig6_maths_run")


ABL_KINDS = [("Health neurons (targeted)", "neuron", "targeted", None, GREEN, "o"),
             ("Random neurons, seed 0", "neuron", "random", "-s0", VERMILLION, "s"),
             ("Random neurons, seed 1", "neuron", "random", "-s1", ORANGE, "s"),
             ("Random heads", "head", "random", None, PURPLE, "D")]
Z95 = 1.959964


def ablation_copies(res: Results) -> list:
    """(kind, copy) pairs: the kinds of ABL_KINDS in order, each by increasing dose."""
    copies = res.models[res.models.run == "ablation"]
    out = []
    for kind in ABL_KINDS:
        _, unit, sel, seed, _, _ = kind
        sub = copies[(copies.unit == unit) & (copies.selection == sel)]
        if seed:
            sub = sub[sub.model.str.endswith(seed)]
        out += [(kind, c) for c in sorted(sub.itertuples(index=False),
                                          key=lambda c: float(c.dose))]
    return out


def dose_text(c) -> str:
    return f"{float(c.dose) * 100:g}%"


def copy_label(kind, c) -> str:
    units = "neurons" if c.unit == "neuron" else "heads"
    if c.selection == "targeted":
        return f"Health {units}, {dose_text(c)}"
    return f"Random {units}, {dose_text(c)}" + (f" (seed {kind[3][-1]})" if kind[3] else "")


def kind_legend(ax) -> None:
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ls="none", ms=4.5, label=n)
                       for n, *_, c, m in ABL_KINDS],
              loc="upper left", bbox_to_anchor=(1.02, 1.0))


def other_subjects(res: Results, model: str):
    """Change on the 13 MMLU-Pro subjects other than health, weighted by questions, with its
    95% interval: the subjects' question sets are disjoint, so their variances add."""
    rows = [res.get(model, "mmlu_pro", "exam", "subject", s) for s in PRO_SUBJECTS[1:]]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    n = sum(r.n for r in rows)
    change = sum(r.n * r.change_pts for r in rows) / n
    se = np.sqrt(sum((r.n * (r.high_pts - r.low_pts) / (2 * Z95)) ** 2 for r in rows)) / n
    return change, change - Z95 * se, change + Z95 * se


def fig_ablation_subjects(res: Results, out: Path, name: str = "fig9_ablation_subjects") -> None:
    pairs = ablation_copies(res)
    if not pairs:
        print(f"skipped {name}: no ablation copy scored yet")
        return
    vals = np.full((len(pairs), len(PRO_SUBJECTS) + 1), np.nan)
    qs = np.ones_like(vals)
    for i, (_, c) in enumerate(pairs):
        for j, (lv, nm) in enumerate([("set", "all")] + [("subject", s) for s in PRO_SUBJECTS]):
            r = res.get(c.model, "mmlu_pro", "exam", lv, nm)
            if r is not None:
                vals[i, j], qs[i, j] = r.change_pts, r.q
    fig, ax = plt.subplots(figsize=(FULL, 0.9 + 0.25 * len(pairs)))
    draw_heat(fig, ax, vals, qs, [copy_label(k, c) for k, c in pairs],
              ["All"] + [SHORT.get(s, s.capitalize()) for s in PRO_SUBJECTS])
    for i in range(1, len(pairs)):  # a gap between kinds of copy
        if pairs[i][0] is not pairs[i - 1][0]:
            ax.axhline(i - 0.5, color="white", lw=2)
    save(fig, out, name)


def fig_ablation_specificity(res: Results, out: Path,
                             name: str = "fig10_ablation_specificity") -> None:
    fig, ax = plt.subplots(figsize=(HALF + 1.5, HALF))
    low = 0.0
    by_kind = {}
    for kind, c in ablation_copies(res):
        h = res.get(c.model, "mmlu_pro", "exam", "subject", "health")
        o = other_subjects(res, c.model)
        if h is not None and o is not None:
            by_kind.setdefault(kind, []).append((c, h, o))
    for kind, pts in by_kind.items():  # each kind joined in dose order, its ends labelled
        color, marker = kind[4], kind[5]
        ax.plot([o[0] for _, _, o in pts], [h.change_pts for _, h, _ in pts], color=color,
                lw=0.8, alpha=0.6)
        for i, (c, h, o) in enumerate(pts):
            ax.errorbar(o[0], h.change_pts, xerr=[[o[0] - o[1]], [o[2] - o[0]]],
                        yerr=[[h.change_pts - h.low_pts], [h.high_pts - h.change_pts]],
                        fmt=marker, color=color, ms=4.5, mfc=color, mec="white", mew=0.5,
                        elinewidth=0.6, ecolor=color, alpha=0.9)
            if i in (0, len(pts) - 1):
                ax.annotate(dose_text(c), (o[0], h.change_pts), xytext=(5, -2),
                            textcoords="offset points", fontsize=6, color=color, va="top")
            low = min(low, h.change_pts, o[1])
    lim = (low * 1.15 - 1.0, 1.5)
    ax.plot(lim, lim, ls="--", color=GREY, lw=0.7)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="\u0394 accuracy, other 13 subjects (pp)",
           ylabel="\u0394 accuracy, health (pp)")
    kind_legend(ax)
    save(fig, out, name)


def fig_ablation_churn(res: Results, out: Path, name: str = "fig11_ablation_churn") -> None:
    fig, ax = plt.subplots(figsize=(HALF + 1.5, HALF * 0.85))
    top = 0.0
    for kind, c in ablation_copies(res):
        r = res.get(c.model, "mmlu_pro", "exam", "set", "all")
        if r is None:
            continue
        ax.plot(r.change_pts, r.changed_pct, marker=kind[5], color=kind[4], ms=4.5, ls="none",
                mec="white", mew=0.5)
        ax.annotate(dose_text(c), (r.change_pts, r.changed_pct), xytext=(4, 3),
                    textcoords="offset points", fontsize=6, color=kind[4])
        top = max(top, r.changed_pct)
    base = res.checks[(res.checks.model == "qwen2.5-1.5b-base") & (res.checks.set == "mmlu_pro")
                      & (res.checks.format == "exam")]
    if len(base) and pd.notna(base.reuse_same_pct.iloc[0]):
        noise = 100 - float(base.reuse_same_pct.iloc[0])
        ax.axhline(noise, ls="--", color=GREY, lw=0.7)
        ax.text(0.98, noise + 1, "rounding only (same weights)", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=6, color=GREY)
    ax.set(ylim=(0, top * 1.12 + 2), xlabel="\u0394 accuracy, all subjects (pp)",
           ylabel="Answers changed (%)")
    kind_legend(ax)
    save(fig, out, name)


def fig_ablation(res: Results, out: Path, name: str = "fig7_ablation_dose") -> None:
    copies = res.models[res.models.run == "ablation"]
    kinds = ABL_KINDS
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True)
    for k, (ax, (lv, nm, title)) in enumerate(zip(axes, (("subject", "health", "MMLU-Pro health"),
                                                         ("set", "all", "MMLU-Pro, all subjects")),
                                                  strict=True)):
        letter(ax, "ab"[k])
        ax.set_title(title)
        if copies.empty:
            pending(ax)
            continue
        for label, unit, sel, seed, color, marker in kinds:
            sub = copies[(copies.unit == unit) & (copies.selection == sel)]
            if seed:
                sub = sub[sub.model.str.endswith(seed)]
            pts = sorted((float(c.dose) * 100, res.get(c.model, "mmlu_pro", "exam", lv, nm))
                         for c in sub.itertuples())
            pts = [(d, r) for d, r in pts if r is not None]
            if pts:
                ax.errorbar([d for d, _ in pts], [r.change_pts for _, r in pts],
                            yerr=[[r.change_pts - r.low_pts for _, r in pts],
                                  [r.high_pts - r.change_pts for _, r in pts]],
                            color=color, marker=marker, ms=3.5, lw=1.1, elinewidth=0.8,
                            label=label)
        ax.set_xscale("log")
        ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlabel("Units zeroed (%)")
        if k == 0:
            ax.set_ylabel(DELTA)
    handles = [Line2D([], [], color=c, marker=m, ms=3.5, lw=1.1, label=n)
               for n, *_, c, m in kinds]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, name)


def fig_checks(res: Results, out: Path) -> None:
    bases = [("qwen2.5-0.5b-base", "Qwen2.5-0.5B"), ("qwen2.5-1.5b-base", "Qwen2.5-1.5B"),
             ("smollm2-1.7b-base", "SmolLM2-1.7B"), ("qwen2.5-7b-base", "Qwen2.5-7B")]
    c = res.checks
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.6), width_ratios=[1, 1.6])
    letter(ax1, "a")
    letter(ax2, "b")
    rows = c[(c.set == "mmlu_pro") & (c.format == "exam") & c.leaderboard_pct.notna()]
    for model, label in bases:
        r = rows[rows.model == model]
        if len(r):
            r = r.iloc[0]
            ax1.plot(r.leaderboard_pct, r.pct, "o", color=BLUE, ms=4)
            ax1.annotate(label, (r.leaderboard_pct, r.pct), xytext=(4, -6),
                         textcoords="offset points", fontsize=6.5)
    ax1.plot([15, 50], [15, 50], ls="--", color=GREY, lw=0.7)
    ax1.set(xlim=(15, 50), ylim=(15, 50), aspect="equal", xlabel="Open LLM Leaderboard (%)",
            ylabel="Ours (%)")
    sets = [("mmlu_pro", "MMLU-Pro", BLUE), ("medmcqa", "MedMCQA", GREEN),
            ("medqa", "MedQA", ORANGE), ("pubmedqa", "PubMedQA", GREY)]
    width = 0.2
    for k, (s, sname, color) in enumerate(sets):
        vals = []
        for model, _ in bases:
            r = c[(c.model == model) & (c.set == s) & (c.format == "exam")]
            ok = len(r) and pd.notna(r.reuse_same_pct.iloc[0])
            vals.append(float(r.reuse_same_pct.iloc[0]) if ok else np.nan)
        ax2.bar(np.arange(len(bases)) + (k - 1.5) * width, vals, width, color=color, label=sname)
    ax2.set_xticks(range(len(bases)), [b for _, b in bases])
    ax2.set_ylim(80, 100.5)
    ax2.set_ylabel("Same answer (%)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig8_scoring_checks")


CAPTIONS = """# Figure captions

Data: {made}. Every change is against the run's own base model on the same questions, in
percentage points (pp), with 95% paired intervals; q is the Benjamini-Hochberg adjusted McNemar
p. "Exam": lettered options after worked examples; "training format": the option the model rates
most likely after "The correct answer is" (per character).

**Figure 1.** Change in accuracy over fine-tuning on MedMCQA for (a) Qwen2.5-7B, (b)
Qwen2.5-1.5B, (c) SmolLM2-1.7B and (d) Qwen2.5-0.5B. Solid: training format; dashed: exam;
dotted: all of MMLU-Pro. Bands: 95% intervals.

**Figure 2.** Change on each MMLU-Pro subject at the last checkpoint (exam). Bold: q < 0.05.

**Figure 3.** Change by MedMCQA specialty at the last checkpoint, in the training format
(filled) and as an exam (open), with 95% intervals; specialties with at least 30 validation
questions. \u2020Dental was not in the fine-tuning data.

**Figure 4.** Change as an exam against change in the training format at the last checkpoint,
per model and medical question set. Points above the diagonal gained more than the exam shows.
\u2020Not in the fine-tuning data.

**Figure 5.** Change on MMLU's 17 subcategories at the last checkpoint (exam). Bold: q < 0.05.

**Figure 6.** Accuracy of Qwen2.5-1.5B fine-tuned on MetaMathQA, at the base model and each
checkpoint. GSM8K: greedy worked answers after five examples; others: exam.

**Figure 7.** Change on MMLU-Pro after zeroing a share of Qwen2.5-1.5B's MLP neurons or attention
heads: (a) health, (b) all subjects. The 1,807 questions used to pick the targeted neurons are
excluded.

**Figure 8.** (a) MMLU-Pro accuracy of the base models, ours against the Open LLM Leaderboard
(dashed: equality). (b) Answers unchanged when the worked examples' computation is reused,
out of 500 questions per set (bf16).

**Figure 9.** Change on each MMLU-Pro subject (exam) for each ablation copy of Qwen2.5-1.5B;
the row gives the share of units zeroed. Bold: q < 0.05.

**Figure 10.** Change on MMLU-Pro health against change on the other 13 subjects (weighted by
questions), per ablation copy, with 95% intervals; labels give the share of units zeroed. Points
below the diagonal lost more on health than elsewhere.

**Figure 11.** Share of MMLU-Pro answers that changed against the change in accuracy, per ablation
copy. Dashed: answers changed by bf16 rounding alone, for the unchanged base model (500
questions).

Questions repeating a fine-tuning item are excluded throughout (278 MedMCQA, 6 MMLU, 1 GSM8K);
for the ablation copies (Figures 7, 9-11), so are the 1,807 MMLU-Pro questions used to pick the
targeted neurons.
"""

ABLATION_CAPTIONS = """# Ablation figure captions

Data: {made}. Copies of Qwen2.5-1.5B with a share of MLP neurons or attention heads zeroed:
health-targeted neurons (picked by attribution on 1,807 MMLU-Pro health questions, which are
excluded here), random neurons (two seeds) and random heads. Every change is against the
unchanged base model on the same MMLU-Pro questions, asked as an exam, in percentage points (pp)
with 95% paired intervals; q is the Benjamini-Hochberg adjusted McNemar p.

**Ablation 1.** Change against the share of units zeroed: (a) health, (b) all subjects.

**Ablation 2.** Change on each subject, per copy. Bold: q < 0.05.

**Ablation 3.** Change on health against change on the other 13 subjects, per copy; labels give
the share of units zeroed. Points below the diagonal lost more on health than elsewhere.

**Ablation 4.** Share of answers changed against the change in accuracy, per copy. Dashed:
answers changed by bf16 rounding alone, for the unchanged base model.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--report", type=Path, required=True, help="folder of eval_report.py JSON")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--drop-pending", action="store_true",
                   help="leave out runs and panels not scored yet, to show partial results")
    p.add_argument("--ablation", action="store_true",
                   help="write only the ablation set (ablation_1..4) and its captions")
    a = p.parse_args()
    OPTIONS["drop_pending"] = a.drop_pending
    a.out.mkdir(parents=True, exist_ok=True)
    for old in list(a.out.glob("[0-9]_*.p*")):  # the earlier, captioned versions
        old.unlink()
    res = Results(a.report)
    print(f"{len(res.models)} models, {len(res.changes)} comparisons, made {res.made}")
    if a.ablation:
        fig_ablation(res, a.out, "ablation_1_dose")
        fig_ablation_subjects(res, a.out, "ablation_2_subjects")
        fig_ablation_specificity(res, a.out, "ablation_3_specificity")
        fig_ablation_churn(res, a.out, "ablation_4_churn")
        (a.out / "captions.md").write_text(ABLATION_CAPTIONS.format(made=res.made))
        print("wrote captions.md")
        return
    fig_over_training(res, a.out)
    fig_heatmap(res, a.out, "mmlu_pro", PRO_SUBJECTS, "fig2_mmlu_pro_subjects", 2.2)
    fig_specialties(res, a.out)
    fig_exam_vs_training(res, a.out)
    fig_heatmap(res, a.out, "mmlu", MMLU_GROUPS, "fig5_mmlu_subcategories", 2.2)
    fig_maths(res, a.out)
    fig_ablation(res, a.out)
    fig_checks(res, a.out)
    fig_ablation_subjects(res, a.out)
    fig_ablation_specificity(res, a.out)
    fig_ablation_churn(res, a.out)
    (a.out / "captions.md").write_text(CAPTIONS.format(made=res.made))
    print("wrote captions.md")


if __name__ == "__main__":
    main()
