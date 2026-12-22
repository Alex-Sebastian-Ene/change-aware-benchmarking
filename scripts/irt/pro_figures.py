"""Presentation figures of the fine-tuning change system on MMLU-Pro, from pro_report.py's and
pro_steps.py's rows. Every estimate uses 200 questions per checkpoint unless the figure says so.

In results/irt/pro/figures:
- 01_how_it_works: V-optimal MIRT and the change system, side by side,
- 02_real_fine_tunes: our own fine-tunes by model and purpose, every subject, against the truth,
- 03_real_runs: the same runs, checkpoint by checkpoint,
- 04_real_errors: their error per subject,
- 05_scenarios: the error for different kinds of fine-tuning and of damage,
- 06_against_voptimal and 07_small_changes: estimated against true changes, and their direction,
- 08_what_each_part_adds: the error after every part of the system,
- 09_index: how exact the capability index is,
- 10_other_methods and 11_tinybenchmarks: other people's estimators on the same models,
- 12_shift and 13_shift_why: changes unlike past ones, and why the system follows them,
- 14_calls: what is called, how often that is wrong and how much is found,
- 15_questions_one_by_one: what both item response models expect of single questions,
- 16_is_irt_worth_it: random questions, our system without IRT, and with it, by number of questions,
- 17_base_without_full_run: how many questions the base has to answer,
- 18_single_pair: one base and one checkpoint, against a whole run.

Figure 14 shows the 95% intervals behind the calls; the other figures show estimates alone.

Run: uv run --group irt --group matrix python scripts/irt/pro_figures.py [first digits ...]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from pro_data import PRO_SUBJECTS, V2  # noqa: E402
from pro_report import DEVELOPMENT, OUT, TRACKER, calls  # noqa: E402

from cabench.track import OVERALL  # noqa: E402

FIGURES = OUT / "figures"
BLUE, ORANGE, GREY, AQUA = "#2a78d6", "#eb6834", "#a3a29c", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
OURS, FIRST, NONE = "updated", "original", "no change"
NAMES = {
    OURS: ("Our change system", BLUE),
    FIRST: ("V-optimal MIRT", ORANGE),
    "random": ("Random questions, both models", GREY),
    "tiny": ("tinyBenchmarks (best of three)", AQUA),
}
RUNS = {
    "qwen2.5-0.5b-health-medmcqa": "Qwen2.5 0.5B\nmedical (MedMCQA)",
    "qwen2.5-1.5b-health-medmcqa": "Qwen2.5 1.5B\nmedical (MedMCQA)",
    "qwen2.5-1.5b-health-medmcqa-seed1": "Qwen2.5 1.5B\nmedical, 2nd run",
    "qwen2.5-7b-health-medmcqa": "Qwen2.5 7B\nmedical (MedMCQA)",
    "smollm2-1.7b-health-medmcqa": "SmolLM2 1.7B\nmedical (MedMCQA)",
    "qwen2.5-1.5b-maths-metamathqa": "Qwen2.5 1.5B\nmaths (MetaMathQA)",
}
SETS = {
    "pro": "409 public\nfine-tunes",
    "team_pro": "Qwen2.5 and SmolLM2,\nmedical and maths",
    "ladders_pro_final": "Damaged copies of\nQwen2.5 1.5B and 7B",
    "built_pro_fresh": "Runs that forget,\ncollapse or recover",
}
CHANGES = LinearSegmentedColormap.from_list("changes", [ORANGE, "#f4f3ef", BLUE])
PURPOSES = {  # by the fine-tune's name, the first that fits; the rest by the leaderboard's type
    "Maths": r"math",
    "Medical": r"medical|biollm",
    "Refusals removed": r"uncensored|abliterated|dolphin",
}
TYPES = {
    "\U0001f4ac": "Chat and instructions",
    "\U0001f536": "Other special subject or style",
    "\U0001f7e2": "Longer pretraining",
    "\U0001f7e9": "Longer pretraining",
}


def start(title, subtitle, size, rows=1, columns=1, **options):
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False, layout="constrained",
                             **options)  # fmt: skip
    for ax in axes.flat:
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, labelsize=9, labelcolor=MUTED)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=0.8)
    # the empty lines keep room for the subtitle
    fig.suptitle(f"{title}\n", x=0.015, ha="left", fontsize=13, weight="bold", color=INK)
    fig.text(0.015, 1 - 0.34 / size[1], subtitle, va="top", fontsize=10, color=MUTED)
    return fig, axes


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=170)
    plt.close(fig)


def legend(fig, ax, columns=3):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="outside lower center",
        ncols=columns,
        frameon=False,
        fontsize=9.5,
        labelcolor=INK,
    )


def label(ax, title="", x="", y=""):
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_xlabel(x, fontsize=9.5, color=MUTED)
    ax.set_ylabel(y, fontsize=9.5, color=MUTED)


def bars(ax, table, systems, width=0.8):
    """Grouped bars with their values: a group per row of table, a colour per system."""
    step = width / len(systems)
    for j, system in enumerate(systems):
        name, colour = NAMES[system]
        x = np.arange(len(table)) + (j - (len(systems) - 1) / 2) * step
        ax.bar(x, table[system], step * 0.94, color=colour, label=name)
        for at, value in zip(x, table[system], strict=True):
            ax.text(at, value, f"{value:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(table)), table.index)
    ax.grid(axis="x", visible=False)


def lying_bars(ax, values, colours, names=None, form="{:.1f}"):
    """One bar per row with its name and value, the first on top."""
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, 0.68, color=colours)
    for at, value in zip(y, values, strict=True):
        ax.text(value, at, " " + form.format(value), va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, values.index if names is None else names, fontsize=9.5, color=INK)
    ax.set_xlim(0, values.max() * 1.15)
    ax.grid(axis="y", visible=False)


def best_of(c, systems, name):
    """The best variant of one method on the development data, per part, as the system `name`."""
    known = c[c.system.str.startswith(systems) & c.source.isin(DEVELOPMENT)]
    best = known.groupby(["part", "system"]).error.mean().unstack().idxmin(axis=1)
    return c[c.system == c.part.map(best)].assign(system=name)


# 01 ------------------------------------------------------------------------------------------


def box(ax, x, y, w, h, text, colour, bold=""):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.1",
            fc=colour + "22",
            ec=colour,
            lw=1.4,
        )
    )
    middle = y + h / 2
    if bold:
        ax.text(
            x + w / 2,
            y + h - 0.2,
            bold,
            ha="center",
            va="top",
            fontsize=9.5,
            weight="bold",
            color=INK,
        )
        middle = y + (h - 0.35) / 2
    ax.text(x + w / 2, middle, text, ha="center", va="center", fontsize=8.8, color=INK)


def arrow(ax, start_at, end_at):
    style = {"arrowstyle": "-|>", "color": MUTED, "lw": 1.4}
    ax.annotate("", xy=end_at, xytext=start_at, arrowprops=style)


def how_it_works():
    fig, axes = start(
        "V-optimal MIRT measures a model. The change system measures what moved.",
        "Both ask a checkpoint 200 of MMLU-Pro's 12,032 questions.",
        (14, 7.4),
    )
    ax = axes[0, 0]
    ax.set(xlim=(0, 14), ylim=(0, 7))
    ax.axis("off")
    ax.text(0, 6.75, "V-optimal MIRT", fontsize=11.5, weight="bold", color=ORANGE)
    row = [
        ("Start", "from the average\nof 1,500 models"),
        ("200 questions", "chosen one by one,\nthe most informative\nfor the score"),
        ("Item response model", "three abilities\nfrom the answers"),
        ("Estimate", "a score. The change is\nthe score minus the base's"),
    ]
    for i, (bold, text) in enumerate(row):
        box(ax, i * 3.55, 5.1, 3.0, 1.35, text, ORANGE, bold)
        if i:
            arrow(ax, (i * 3.55 - 0.52, 5.78), (i * 3.55 - 0.03, 5.78))
    ax.text(0, 4.45, "Our change system", fontsize=11.5, weight="bold", color=BLUE)
    box(
        ax,
        0,
        2.3,
        2.5,
        1.8,
        "the base has answered\nall 12,032 questions",
        BLUE,
        "Start from the base",
    )
    box(ax, 3.0, 3.3, 2.7, 0.95, "most likely to show\na change of this base", BLUE, "100 chosen")
    box(ax, 3.0, 2.1, 2.7, 0.95, "in every subject, new\nat every checkpoint", BLUE, "100 random")
    box(
        ax,
        6.2,
        3.3,
        2.7,
        0.95,
        "which abilities moved\naway from the base's",
        BLUE,
        "Item response model",
    )
    box(
        ax,
        6.2,
        2.1,
        2.7,
        0.95,
        "the score of models that\nanswered like this one",
        BLUE,
        "Kernel regression",
    )
    box(ax, 9.4, 2.3, 2.1, 1.8, "past fine-tunes\nshow how both\nare wrong", BLUE, "Learned\n")
    box(
        ax,
        12.0,
        2.3,
        2.0,
        1.8,
        "they alone can\noverrule what\nwas learned",
        BLUE,
        "Random\nanswers check\n",
    )
    for a, b in (
        ((2.5, 3.5), (2.97, 3.75)),
        ((2.5, 2.9), (2.97, 2.6)),
        ((5.7, 3.75), (6.17, 3.75)),
        ((5.7, 2.6), (6.17, 2.6)),
        ((5.7, 3.4), (6.17, 2.95)),
        ((5.7, 2.95), (6.17, 3.4)),
        ((8.9, 3.75), (9.37, 3.5)),
        ((8.9, 2.6), (9.37, 2.9)),
        ((11.5, 3.2), (11.97, 3.2)),
    ):
        arrow(ax, a, b)
    row = [
        ("Look back", "over the run's earlier\ncheckpoints"),
        ("Subjects help each other", "by how they moved together\nin past fine-tunes"),
        ("Report", "score, index, and per subject:\nup, down, no change, not sure"),
    ]
    for i, (bold, text) in enumerate(row):
        box(ax, i * 4.95, 0.2, 4.1, 1.15, text, BLUE, bold)
        if i:
            arrow(ax, (i * 4.95 - 0.8, 0.78), (i * 4.95 - 0.05, 0.78))
    ax.plot([13, 13, 1.5, 1.5], [2.3, 1.72, 1.72, 1.72], color=MUTED, lw=1.4)
    arrow(ax, (1.5, 1.73), (1.5, 1.38))
    save(fig, "01_how_it_works.png")


# 02 to 05: real fine-tunes and scenarios -----------------------------------------------------


def heat(ax, values, marks, title):
    ax.imshow(values, cmap=CHANGES, vmin=-10, vmax=10, aspect="auto")
    for (i, j), v in np.ndenumerate(values.to_numpy()):
        text = f"{v:+.1f}" + (" *" if marks is not None and marks[i, j] else "")
        ax.text(j, i, text, ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(values.shape[1]), [RUNS[r] for r in values], fontsize=7.6)
    ax.xaxis.tick_top()
    ax.grid(visible=False)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)


def real_fine_tunes(d, k=500):
    last = d[(d.source == "team_pro") & (d.k == k) & (d.seed == 0) & (d.checkpoint == 4)]
    wide = {
        v: last.pivot(index="area", columns="run", values=v)[list(RUNS)]
        for v in ("change", "true_change", "call")
    }
    order = [OVERALL, *wide["true_change"].mean(1).drop(OVERALL).sort_values().index]
    fig, axes = start(
        "What each fine-tune changed on MMLU-Pro, subject by subject",
        "Last checkpoint against its base, in points. * the system called it up or down.",
        (15, 7.4),
        1,
        2,
        sharey=True,
    )
    called = wide["call"].loc[order].isin(["up", "down"]).to_numpy()
    heat(axes[0, 0], wide["change"].loc[order], called, f"Our estimate, {k} questions (4%)")
    heat(axes[0, 1], wide["true_change"].loc[order], None, "Truth, all 12,032 questions")
    names = ["All of MMLU-Pro", *(a.capitalize() for a in order[1:])]
    axes[0, 0].set_yticks(range(len(order)), names, fontsize=9.5)
    save(fig, "02_real_fine_tunes.png")


def real_runs(c):
    c = c[(c.source == "team_pro") & (c.part == "whole") & (c.seed == 0)]
    fig, axes = start(
        "Following a real fine-tune with 200 questions per checkpoint",
        "Change of the MMLU-Pro score since the base, in points",
        (13, 7),
        2,
        3,
        sharex=True,
        sharey=True,
    )
    for ax, (run, name) in zip(axes.flat, RUNS.items(), strict=True):
        g = c[c.run == run].sort_values("checkpoint")
        truth = g[g.system == OURS]
        ax.axhline(0, color=MUTED, lw=1)
        ax.plot(
            truth.checkpoint + 1,
            truth.true_change,
            color=INK,
            lw=6,
            alpha=0.2,
            label="Truth, all 12,032 questions",
        )
        for system in (FIRST, OURS):
            line, (title, colour) = g[g.system == system], NAMES[system]
            ax.plot(
                line.checkpoint + 1,
                line.change,
                color=colour,
                lw=2,
                marker="o",
                ms=7,
                mec="white",
                label=title,
            )
        ax.set_xticks(range(1, 6))
        label(ax, name.replace("\n", ", "))
    for ax in axes[-1]:
        ax.set_xlabel("Checkpoint", fontsize=9.5, color=MUTED)
    legend(fig, axes[0, 0])
    save(fig, "03_real_runs.png")


def real_errors(c):
    fig, axes = start(
        "Error on every real fine-tune",
        "Average over five checkpoints, 200 questions each, in points",
        (13, 7.4),
        2,
    )
    titles = {"subject": "Each of the 14 subjects", "whole": "All of MMLU-Pro"}
    for ax, (part, title) in zip(axes[:, 0], titles.items(), strict=True):
        g = c[(c.source == "team_pro") & (c.part == part) & c.run.isin(RUNS)]
        table = g.groupby(["run", "system"]).error.mean().unstack().loc[list(RUNS)]
        table.index = [RUNS[r] for r in table.index]
        bars(ax, table, (FIRST, "tiny", OURS))
        label(ax, title, y="Points")
    legend(fig, axes[0, 0])
    save(fig, "04_real_errors.png")


def scenario_of(c):
    """The kind of fine-tuning or damage of every row."""
    models = pd.read_csv(V2 / "models.csv").drop_duplicates("model").set_index("model").type
    out = c.run.map(models).str[0].map(TYPES)
    for purpose, words in reversed(PURPOSES.items()):
        short = c.run.str.split("__").str[-1]
        out = out.mask((c.source == "pro") & short.str.contains(words, case=False), purpose)
    case = c.run.str.split(" | ", regex=False).str[0]
    cases = {
        "healthy": "Healthy run",
        "specialised": "One subject gains alone",
        "forgetting": "One subject is forgotten",
        "sudden collapse": "Sudden collapse",
        "slow collapse": "Slow collapse",
        "recovery": "Breaks and recovers",
    }
    out = out.mask(c.source.str.startswith("built"), case.map(cases))
    damage = np.select(
        [c.run.str.contains("targeted"), c.run.str.contains("noise")],
        ["Damage aimed at one subject", "Noise on all weights"],
        "Neurons or heads removed",
    )
    out = out.mask(c.source.str.startswith("ladders"), pd.Series(damage, c.index))
    return out.mask(
        c.source == "team_pro",
        np.where(c.run.str.contains("maths"), "Maths (MetaMathQA)", "Medical (MedMCQA)"),
    )


def scenarios(c):
    c = c[c.source.isin(SETS) & (c.part == "subject") & c.system.isin([OURS, FIRST])]
    c = c.assign(scenario=scenario_of(c)).dropna(subset="scenario")
    table = c.groupby(["source", "scenario", "system"]).error.mean().unstack()
    size = (
        c[c.system == OURS]
        .groupby(["source", "scenario"])
        .true_change.apply(lambda x: x.abs().mean())
    )
    n = c.groupby(["source", "scenario"]).run.nunique()
    fig, axes = start(
        "How it does in different kinds of fine-tuning",
        "Average error per subject in points, 200 questions per checkpoint",
        (14, 8.4),
        2,
        2,
    )
    titles = {
        "pro": "Public fine-tunes, by purpose",
        "team_pro": "Followed over five checkpoints",
        "built_pro_fresh": "Runs built to go wrong",
        "ladders_pro_final": "Damaged on purpose",
    }
    for ax, (source, title) in zip(axes.flat, titles.items(), strict=True):
        t = table.loc[source]
        t = t.assign(size=size.loc[source]).sort_values("size")
        y = np.arange(len(t))[::-1]
        for system, off in ((FIRST, 0.2), (OURS, -0.2)):
            name, colour = NAMES[system]
            ax.barh(y + off, t[system], 0.37, color=colour, label=name)
            for at, value in zip(y + off, t[system], strict=True):
                ax.text(value, at, f" {value:.1f}", va="center", fontsize=9, color=INK)
        ticks = [f"{s} ({n.loc[source, s]})\nmoved {v:.1f}" for s, v in t["size"].items()]
        ax.set_yticks(y, ticks, fontsize=9)
        ax.set_xlim(0, t[[FIRST, OURS]].to_numpy().max() * 1.15)
        ax.grid(axis="y", visible=False)
        label(ax, title)
    fig.text(
        0.985,
        0.012,
        "Number of runs in brackets. `moved` is the average true change per subject.",
        ha="right",
        fontsize=8.5,
        color=MUTED,
    )
    legend(fig, axes[0, 0], 2)
    save(fig, "05_scenarios.png")


# 06 to 09: against V-optimal MIRT ------------------------------------------------------------


def against_voptimal(c):
    c = c[c.source.isin(SETS)]
    fig, axes = start(
        "Against V-optimal MIRT: closer to the truth on every test set",
        "200 questions per checkpoint",
        (14, 9),
        2,
        2,
    )
    for ax, part in zip(axes[0], ("subject", "whole"), strict=True):
        table = c[c.part == part].groupby(["source", "system"]).error.mean().unstack()
        table = table.loc[list(SETS)].rename(index=SETS)
        bars(ax, table, (FIRST, OURS))
        ax.tick_params(axis="x", labelsize=8)
        title = "each subject" if part == "subject" else "all of MMLU-Pro"
        label(ax, f"Average error, {title}", y="Points")
    shown = c[(c.source == "pro") & (c.part == "subject") & (c.seed == 0)]
    for ax, system in zip(axes[1], (FIRST, OURS), strict=True):
        g, (name, colour) = shown[shown.system == system], NAMES[system]
        ax.plot([-30, 30], [-30, 30], color=INK, lw=1)
        ax.scatter(g.change, g.true_change, s=7, alpha=0.3, color=colour, lw=0)
        slope, at = np.polyfit(g.change, g.true_change, 1)
        ax.text(
            0.03,
            0.95,
            f"slope {slope:.2f} (1 is honest)\n"
            f"spread of the error {(g.change - g.true_change).std():.1f} points",
            va="top",
            transform=ax.transAxes,
            fontsize=9.5,
            color=INK,
        )
        ax.set(xlim=(-30, 30), ylim=(-30, 30))
        label(
            ax,
            f"{name}: 14 subjects of 409 fine-tunes",
            "Estimated change (points)",
            "True change (points)",
        )
    legend(fig, axes[0, 0], 2)
    save(fig, "06_against_voptimal.png")


def small_changes(c, d):
    more = d[(d.k == 500) & d.source.isin(SETS)].assign(system="more", part="subject")
    c = pd.concat([c[c.source.isin(SETS)], more[more.area != OVERALL]])
    c = c[(c.part == "subject") & (c.true_change != 0)]
    right = 100 * (np.sign(c.change) == np.sign(c.true_change))
    edges, ticks = [0, 1, 2, 4, 8, 100], ["under 1", "1 to 2", "2 to 4", "4 to 8", "over 8"]
    fig, axes = start(
        "How small a change still gets the right direction",
        "Share of subject changes with the right sign, in percent. 50 is a coin toss.",
        (12, 5),
        1,
        2,
        sharey=True,
    )
    single = c.source == "pro"
    panels = ((single, "Single fine-tunes"), (~single, "Runs of several checkpoints"))
    for ax, (at, title) in zip(axes[0], panels, strict=True):
        bins = pd.cut(c.true_change[at].abs(), edges)
        table = right[at].groupby([c.system[at], bins], observed=True).mean().unstack()
        for system in (FIRST, "tiny", OURS):
            name, colour = NAMES[system]
            line = table.loc[system].to_numpy()
            ax.plot(line, color=colour, lw=2, marker="o", ms=7, mec="white", label=name)
        ax.plot(
            table.loc["more"].to_numpy(),
            color=BLUE,
            lw=1.6,
            ls="--",
            label="Our change system, 500 questions",
        )
        for i, value in enumerate(table.loc[OURS]):
            ax.text(i, value + 2.2, f"{value:.0f}", ha="center", fontsize=9, color=INK)
        ax.axhline(50, color=MUTED, lw=1, ls=":")
        ax.set_xticks(range(5), ticks)
        ax.set_ylim(40, 104)
        label(ax, title, "Size of the true change (points)", "Right (%)" if at is single else "")
    legend(fig, axes[0, 0], 4)
    save(fig, "07_small_changes.png")


STEPS = {
    "V-optimal MIRT": "V-optimal MIRT, minus the\nbase's known score",
    "start from the base": "Start from the base,\nhalf of the questions random",
    "learned correction": "Correct it with what past\nfine-tunes have taught",
    "kernel regression": "Second opinion:\nkernel regression",
    "random answers check it": "Let the random answers\noverrule it",
    "look back": "Look back over the run",
    "subjects together": "Subjects help each other",
}


def steps_error(steps, part="subject"):
    s = steps[(steps.target == OVERALL) == (part == "whole")]
    error = s.change - s.true_change
    g = error.groupby([s.source, s.name])
    return g.apply(lambda e: e.abs().mean()).unstack(0), g.std().unstack(0)


def what_each_part_adds(steps):
    fig, axes = start(
        "What each part adds",
        "Average error per subject in points, 200 questions. Starting from the base only pays off "
        "once past fine-tunes have taught when not to trust it.",
        (15, 6.6),
        1,
        3,
        sharey=True,
    )
    error, spread = steps_error(steps)
    sources = {
        "pro": "409 public fine-tunes (one checkpoint)",
        "team_pro": "Qwen2.5 and SmolLM2, medical and maths",
        "built_pro_fresh": "Runs that forget, collapse or recover",
    }
    for ax, (source, title) in zip(axes[0], sources.items(), strict=True):
        values = error.loc[list(STEPS), source]
        lying_bars(ax, values, [ORANGE] + [BLUE] * 6, list(STEPS.values()), "{:.2f}")
        s = spread[source]
        label(
            ax,
            title,
            f"Spread of the error: {s['V-optimal MIRT']:.1f} points before, "
            f"{s['subjects together']:.1f} after",
        )
    save(fig, "08_what_each_part_adds.png")


def index_figure(runs):
    fig, axes = start(
        "The capability index: one number, as exact as the average",
        "Epoch's index, fitted on MMLU-Pro's 14 subjects, 200 questions",
        (10, 4.8),
        1,
        2,
    )
    r = runs[(runs.k == 200) & runs.source.isin(["pro", "team_pro", "built_pro_fresh"])]
    share = {
        n: 100
        * (r[f"{n}_change"] - r[f"true_{n}_change"]).abs().groupby(r.source).mean()
        / r[f"true_{n}_change"].abs().groupby(r.source).mean()
        for n in ("average", "index")
    }
    ax, share = axes[0, 0], pd.DataFrame(share)
    for j, (name, colour) in enumerate((("average", GREY), ("index", AQUA))):
        x = np.arange(len(share)) + (j - 0.5) * 0.38
        ax.bar(x, share[name], 0.36, color=colour, label=f"The {name}")
        for at, value in zip(x, share[name], strict=True):
            ax.text(at, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    short = {
        "pro": "Public\nfine-tunes",
        "team_pro": "Medical\nand maths",
        "built_pro_fresh": "Runs that\ngo wrong",
    }
    ax.set_xticks(range(len(share)), [short[s] for s in share.index])
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    label(ax, "How exact each is", "", "Error, % of a typical change")
    ax, g = axes[0, 1], r[r.source == "pro"]
    g = g[g.seed == 0]
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(0, color=MUTED, lw=1)
    ax.scatter(g.true_index_change, g.index_change, s=9, alpha=0.4, color=AQUA, lw=0)
    most = np.abs(g[["true_index_change", "index_change"]]).to_numpy().max() * 1.05
    ax.plot([-most, most], [-most, most], color=INK, lw=1)
    label(
        ax,
        "Index change of 409 fine-tunes",
        "True (10 is one standard deviation of models)",
        "Estimated",
    )
    save(fig, "09_index.png")


# 10 and 11: other people's methods -----------------------------------------------------------

METHODS = {
    OURS: "Our change system",
    "tiny": "tinyBenchmarks (2024)\nbest of its three estimators",
    "kernel ridge, random questions": "mRMR++ (October 2026)\nits regression, random questions",
    "FAQ, model only": "FAQ (October 2026)\nits factor model alone",
    FIRST: "V-optimal MIRT",
    "mRMR++": "mRMR++ (October 2026)\nas published",
    "FAQ": "FAQ (October 2026)\nas published",
    "random": "Random questions,\nboth models",
}


def other_methods(c):
    c = c[c.source.isin(SETS) & c.system.isin(METHODS)]
    fig, axes = start(
        "Against the latest efficient evaluation methods",
        "Average error of the estimated change after fine-tuning, mean of four test sets, in "
        "points. 200 questions",
        (14, 6.4),
        1,
        2,
    )
    colours = {OURS: BLUE, "tiny": AQUA, FIRST: ORANGE}
    nothing = (
        c[c.system == OURS].groupby(["part", "source"]).true_change.apply(lambda x: x.abs().mean())
    )
    titles = {"subject": "Each subject", "whole": "All of MMLU-Pro"}
    for ax, (part, title) in zip(axes[0], titles.items(), strict=True):
        error = c[c.part == part].groupby(["system", "source"]).error.mean().unstack().mean(1)
        error = error.loc[list(METHODS)].sort_values()
        lying_bars(
            ax,
            error,
            [colours.get(s, GREY) for s in error.index],
            [METHODS[s] for s in error.index],
        )
        ax.axvline(nothing[part].mean(), color=INK, lw=1, ls=":")
        ax.text(nothing[part].mean(), -0.75, " assume no change", fontsize=8.5, color=MUTED)
        label(ax, title)
    fig.supxlabel(
        "None of them was made for changes by subject after fine-tuning. "
        "Each got its better setting on development data.",
        fontsize=8.5,
        color=MUTED,
    )
    save(fig, "10_other_methods.png")


def tiny_benchmarks(c):
    c = c[c.source.isin(SETS)]
    fig, axes = start(
        "Our estimator against tinyBenchmarks' three",
        "200 questions per checkpoint. Average error per subject, in points",
        (14, 5.2),
        1,
        4,
        sharey=True,
    )
    names = {
        "tinyBenchmarks anchors": "Anchor points",
        "tinyBenchmarks p-IRT": "p-IRT",
        "tinyBenchmarks gp-IRT": "gp-IRT",
        OURS: "Our change\nsystem",
    }
    for ax, (source, title) in zip(axes[0], SETS.items(), strict=True):
        g = c[(c.source == source) & (c.part == "subject")]
        error = g.groupby("system").error.mean().loc[list(names)]
        lying_bars(ax, error, [AQUA] * 3 + [BLUE], list(names.values()), "{:.2f}")
        label(ax, title.replace("\n", " ") if source == "pro" else title)
    save(fig, "11_tinybenchmarks.png")


# 12 and 13: distribution shift ---------------------------------------------------------------


def shift(c):
    c = c[c.source.isin(SETS) & (c.part == "subject")]
    edges, ticks = [0, 2, 4, 8, 16, 100], ["under 2", "2 to 4", "4 to 8", "8 to 16", "over 16"]
    bins = pd.cut(c.true_change.abs(), edges, include_lowest=True)
    table = c.error.groupby([c.system, bins], observed=True).mean().unstack()
    fig, axes = start(
        "Unusual changes: the lowest error at every size, but very large ones are underestimated",
        "All four test sets, 200 questions per checkpoint",
        (14, 5),
        1,
        2,
    )
    ax = axes[0, 0]
    for system in (FIRST, "tiny", OURS):
        name, colour = NAMES[system]
        line = table.loc[system].to_numpy()
        ax.plot(line, color=colour, lw=2, marker="o", ms=7, mec="white", label=name)
        for i, value in enumerate(line if system == OURS else ()):
            ax.text(i, value - 0.16, f"{value:.1f}", ha="center", va="top", fontsize=9, color=INK)
    ax.set_xticks(range(5), ticks)
    ax.set_ylim(0)
    label(
        ax, "Error by how far the subject moved", "True change (points)", "Average error (points)"
    )
    ax, e = axes[0, 1], c[c.true_change.abs() > 8]
    kept = 100 * e.change.mul(np.sign(e.true_change)).groupby([e.source, e.system]).mean().unstack()
    kept = kept.div(e[e.system == OURS].true_change.abs().groupby(e.source).mean(), axis=0)
    kept = kept.loc[[s for s in SETS if s in kept.index]].rename(index=SETS)
    for j, system in enumerate((FIRST, "tiny", OURS)):
        x = np.arange(len(kept)) + (j - 1) * 0.27
        ax.bar(x, kept[system], 0.25, color=NAMES[system][1])
        for at, value in zip(x, kept[system], strict=True):
            ax.text(at, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(100, color=INK, lw=1, ls=":")
    ax.set_xticks(range(len(kept)), kept.index, fontsize=8)
    ax.grid(axis="x", visible=False)
    label(ax, "Changes of more than 8 points: how much of it is seen", "", "% of the true change")
    legend(fig, axes[0, 0])
    save(fig, "12_shift.png")


def shift_why(steps):
    """What the random answers do when a change is unlike past ones."""
    rows = pd.read_parquet(TRACKER / "built_pro_fresh.parquet")
    rows = rows[(rows.k == 200) & (rows.target != OVERALL) & rows.target.isin(PRO_SUBJECTS)]
    weight = rows.learned_var * rows.fresh / (rows.learned_var * rows.fresh + rows.sample_var)
    size = pd.cut(100 * rows.learned.abs(), [0, 2, 4, 6, 8, 12, 100])
    fig, axes = start(
        "How it adapts: the further a change is from past ones, the more the random answers count",
        "Runs built to go wrong, 200 questions per checkpoint",
        (15, 5.2),
        1,
        3,
    )
    ax, line = axes[0, 0], 100 * weight.groupby(size, observed=True).mean()
    ax.bar(range(len(line)), line, 0.7, color=BLUE)
    for at, value in enumerate(line):
        ax.text(at, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(6), ["0-2", "2-4", "4-6", "6-8", "8-12", "12+"])
    ax.grid(axis="x", visible=False)
    label(
        ax,
        "1. Random answers get more weight",
        "Size of the learned estimate (points)",
        "Weight of the random answers (%)",
    )
    s = steps[steps.source == "built_pro_fresh"]
    run = s.run.str.split(" | ", regex=False)
    s = s.assign(case=run.str[0], at=run.str[1])
    names = {
        "learned correction": ("Learned from past fine-tunes only", GREY, 1.8),
        "subjects together": ("with the random answers' check, subjects together", BLUE, 2.4),
    }
    panels = (
        ("sudden collapse", "2. A sudden collapse, all of MMLU-Pro"),
        ("forgetting", "3. One subject is forgotten: only a part is seen"),
    )
    for ax, (case, title) in zip(axes[0, 1:], panels, strict=True):
        mine = s[(s.case == case) & (s.target == (s["at"] if case == "forgetting" else OVERALL))]
        truth = mine[mine.name == "subjects together"].groupby("step").true_change.mean()
        ax.plot(truth.index + 1, truth, color=INK, lw=6, alpha=0.2, label="Truth")
        for step, (name, colour, width) in names.items():
            line = mine[mine.name == step].groupby("step").change.mean()
            ax.plot(
                line.index + 1,
                line,
                color=colour,
                lw=width,
                marker="o",
                ms=5,
                mec="white",
                label=name,
            )
        ax.axhline(0, color=MUTED, lw=1)
        label(ax, title, "Checkpoint", "Change since the base (points)")
    legend(fig, axes[0, 1], 4)
    save(fig, "13_shift_why.png")


# 14 ------------------------------------------------------------------------------------------


def call_figure(d):
    d = d[d.source.isin(SETS) & (d.area != OVERALL)]
    table = calls(d).loc["subject"]
    fig, axes = start(
        "Calls: a change is called only if its whole 95% interval is beyond the run noise",
        "Every subject of every checkpoint since the base. Run noise: 2 points for a subject",
        (15, 5),
        1,
        3,
        sharey=False,
    )
    columns = {
        "wrong of them %": "Up and down calls that are wrong (%)",
        "interval holds truth %": "95% intervals that hold the truth (%)",
        "found %": "Changes of 4 points or more that are found (%)",
    }
    for ax, (column, title) in zip(axes[0], columns.items(), strict=True):
        wide = table[column].unstack().loc[list(SETS)]
        for j, (k, colour) in enumerate(((200, "#9cc3ee"), (500, BLUE))):
            x = np.arange(len(wide)) + (j - 0.5) * 0.38
            ax.bar(x, wide[k], 0.36, color=colour, label=f"{k} questions")
            for at, value in zip(x, wide[k], strict=True):
                ax.text(
                    at,
                    value,
                    f"{value:.0f}" if column[0] != "w" else f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=INK,
                )
        ax.set_xticks(range(len(wide)), [SETS[s] for s in wide.index], fontsize=7.2)
        ax.grid(axis="x", visible=False)
        label(ax, title)
    axes[0, 1].axhline(95, color=INK, lw=1, ls=":")
    axes[0, 1].set_ylim(80, 101)
    legend(fig, axes[0, 0], 2)
    save(fig, "14_calls.png")


# 15 to 18: what the system needs -------------------------------------------------------------


def question_by_question(q):
    fig, axes = start(
        "A fine-tune mostly keeps its base's answers. MIRT does not know that, our version does.",
        "Last checkpoint of each real fine-tune, 200 questions asked. Chance of a right answer to "
        "the questions that were not asked, in percent.",
        (14, 5.4),
        1,
        2,
    )
    names = {
        "right": ("Truth", "#c9c7bf"),
        "mirt": ("V-optimal MIRT expects", ORANGE),
        "ours": ("Ours, which knows the base's answer, expects", BLUE),
    }
    table = 100 * q.groupby(["base_right", "run"])[list(names)].mean()
    titles = {1: "Questions that the base got right", 0: "Questions that the base got wrong"}
    for ax, (right, title) in zip(axes[0], titles.items(), strict=True):
        t = table.loc[right].loc[list(RUNS)]
        for j, (column, (name, colour)) in enumerate(names.items()):
            x = np.arange(len(t)) + (j - 1) * 0.27
            ax.bar(x, t[column], 0.25, color=colour, label=name)
            for at, value in zip(x, t[column], strict=True):
                ax.text(at, value, f"{value:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(t)), [RUNS[r] for r in t.index], fontsize=6.4)
        ax.grid(axis="x", visible=False)
        label(ax, title)
    legend(fig, axes[0, 0])
    save(fig, "15_questions_one_by_one.png")


NEEDS = {  # colour, line style
    "checkpoint only": ("k random questions, minus the base's known score", "#b9b7af", "--"),
    "same random questions": ("the same k random questions for both models", GREY, "-"),
    "no IRT": ("our system without IRT", AQUA, "-"),
    "ours": ("our system", BLUE, "-"),
}
TESTS = {
    "pro": "409 public fine-tunes",
    "team_pro": "Qwen2.5 and SmolLM2, medical and maths",
}
PARTS = {"whole": "all of MMLU-Pro", "subject": "each subject"}


def is_irt_worth_it(needs, c):
    n = needs[needs.way == "run"]
    table = n.groupby(["source", "part", "system", "k"]).error.mean()
    first = c[c.system == FIRST].groupby(["source", "part"]).error.mean()
    fig, axes = start(
        "Is IRT worth it? Yes: with 200 questions it takes another 11 to 41% off the error",
        "Average error of the estimated change by questions per checkpoint, in points. "
        "The base is fully evaluated. Both axes are logarithmic.",
        (13, 8.6),
        2,
        2,
        sharex=True,
    )
    for row, (source, test) in zip(axes, TESTS.items(), strict=True):
        for ax, (part, title) in zip(row, PARTS.items(), strict=True):
            for system, (name, colour, style) in NEEDS.items():
                line = table[source, part, system]
                ax.plot(line.index, line, color=colour, ls=style, lw=2, marker="o", ms=6,
                        mec="white", label=name)  # fmt: skip
                up = {"ours": 0.82, "no IRT": 1.1, "same random questions": 0.82}.get(system)
                for k, value in line.items() if up else ():
                    ax.text(k, value * up, f"{value:.1f}", ha="center", fontsize=8.5, color=INK)
            ax.plot(200, first[source, part], "D", color=ORANGE, ms=8, mec="white",
                    label="V-optimal MIRT")  # fmt: skip
            ax.set(xscale="log", yscale="log", ylim=(0.75 * line.min(), None))
            ax.minorticks_off()
            ax.set_xticks([50, 100, 200, 500], ["50", "100", "200", "500"])
            ticks = [v for v in (0.5, 1, 2, 4, 8, 16) if ax.get_ylim()[0] < v < ax.get_ylim()[1]]
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            label(ax, f"{test}: {title}", "Questions per checkpoint" if row is axes[-1] else "",
                  "Points")  # fmt: skip
    legend(fig, axes[0, 0])
    save(fig, "16_is_irt_worth_it.png")


def base_without_full_run(needs):
    n = needs[(needs.way == "run") & (needs.k == 200)]
    table = n.groupby(["source", "part", "system"]).error.mean()
    names = {
        "ours": "all 12,032 questions",
        "public base": "none: the leaderboard's\npublished answers",
        "base 2000": "2,100 questions",
        "base 500": "600 questions",
        "base 100": "200 questions",
        "same random questions": "200, without our system\n(same random questions)",
    }
    fig, axes = start(
        "The base needs no full run: published answers do, and 200 questions cost 0.3 points",
        "Average error of the estimated change by how many questions the base was asked, "
        "200 questions per checkpoint, in points",
        (14, 7),
        2,
        2,
    )
    for row, (source, test) in zip(axes, TESTS.items(), strict=True):
        for ax, (part, title) in zip(row, PARTS.items(), strict=True):
            t = table[source, part]
            t = t.loc[[s for s in names if s in t.index]]
            lying_bars(ax, t, [GREY if s.startswith("same") else BLUE for s in t.index],
                       [names[s] for s in t.index], "{:.2f}")  # fmt: skip
            label(ax, f"{test}: {title}")
    save(fig, "17_base_without_full_run.png")


def single_pair(needs, c):
    n = needs[(needs.source == "team_pro") & (needs.k == 200)]
    error = n.groupby(["part", "system", "way"]).error.mean()
    first = c[(c.source == "team_pro") & (c.system == FIRST)].groupby("part").error.mean()
    fig, axes = start(
        "One base and one checkpoint are enough",
        "Qwen2.5 and SmolLM2, medical and maths, 200 questions per checkpoint, the base fully "
        "evaluated unless it says so. Average error of the estimated change, in points",
        (13, 3.8),
        1,
        2,
    )
    for ax, (part, title) in zip(axes[0], PARTS.items(), strict=True):
        e = error[part]
        values = pd.Series({
            "Same random questions": e["same random questions", "run"],
            "V-optimal MIRT": first[part],
            "Ours, one pair alone": e["ours", "pair"],
            "Ours, as part of a run": e["ours", "run"],
            "Ours, one pair, the base was\nasked 200 questions": e["base 100", "pair"],
        })  # fmt: skip
        lying_bars(ax, values, [GREY, ORANGE, BLUE, BLUE, BLUE], form="{:.2f}")
        label(ax, title[0].upper() + title[1:])
    save(fig, "18_single_pair.png")


def main():
    files = ("rows", "compared", "runs", "steps", "needs", "questions")
    read = [pd.read_parquet(OUT / f"{name}.parquet") for name in files]
    d, c, runs, steps, needs, asked = (x[~x.run.str.contains("twin")] for x in read)
    # the adaptive V-optimal MIRT of original.py is one of the two variants
    best = best_of(c, "tiny", "tiny"), best_of(c, "V-optimal", FIRST)
    c = pd.concat([c[c.system != FIRST], *best], ignore_index=True)
    figures = {
        "01": how_it_works,
        "02": lambda: real_fine_tunes(d),
        "03": lambda: real_runs(c),
        "04": lambda: real_errors(c),
        "05": lambda: scenarios(c),
        "06": lambda: against_voptimal(c),
        "07": lambda: small_changes(c, d),
        "08": lambda: what_each_part_adds(steps),
        "09": lambda: index_figure(runs),
        "10": lambda: other_methods(c),
        "11": lambda: tiny_benchmarks(c),
        "12": lambda: shift(c),
        "13": lambda: shift_why(steps),
        "14": lambda: call_figure(d),
        "15": lambda: question_by_question(asked),
        "16": lambda: is_irt_worth_it(needs, c),
        "17": lambda: base_without_full_run(needs),
        "18": lambda: single_pair(needs, c),
    }
    for number, draw in figures.items():
        if not sys.argv[1:] or number in sys.argv[1:]:
            draw()


if __name__ == "__main__":
    main()
