"""
Draw the figures in figures/ from the saved results.

    python make_figures.py      # needs run_experiment.py (and check_recall.py for the last figure)
"""
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, FIGURES = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
PLACE, OBJECT, MIXED, SILENT = "#3C78D8", "#E69138", "#6AA84F", "#B7B7B7"
LINKS, NO_LINKS, GREY = "#C2185B", "#7F7F7F", "#555555"
PLACE_CELL, OBJECT_CELL = 264, 384            # the two example neurons (seed 0) used in the diagnostic plots

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIGURES, name))
    plt.close(fig)
    print("wrote figures/" + name)


def cell_types(summary):
    """Where the 400 memory neurons end up, objects moving vs never moving (mean of the seeds)."""
    types = [("place", PLACE), ("object", OBJECT), ("mixed", MIXED), ("silent", SILENT)]
    conditions = [("moving", "Objects move\nevery episode"), ("fixed", "Objects never\nmove (control)")]
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    for row, (cond, name) in enumerate(conditions):
        runs = [r for r in summary if r["condition"] == cond]
        left, small = 0.0, []
        for t, color in types:
            n = np.mean([r["counts"][t] for r in runs])
            ax.barh(row, n, left=left, color=color, height=0.62, edgecolor="white", linewidth=1)
            if n >= 40:                                   # wide enough: label inside
                ax.text(left + n / 2, row, f"{t}\n{n:.0f}", ha="center", va="center", fontsize=8, color="white")
            elif n >= 0.5:                                # narrow: listed under the bar
                small.append(f"{t} {n:.0f}")
            left += n
        if small:
            ax.text(400, row + 0.36, "  ·  ".join(small), ha="right", va="top", fontsize=8, color="#333333")
    ax.set_yticks(range(len(conditions)), [c[1] for c in conditions])
    ax.set_ylim(1.75, -0.45)
    ax.set_xlim(0, 400)
    ax.set_xlabel("Memory neurons (mean of 3 seeds)")
    ax.set_title("Moving objects give separate object cells; fixed objects give mixed place + object cells")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "cell_types.png")


def recall_over_training(summary):
    runs = [r for r in summary if r["condition"] == "moving"]
    smooth = lambda v: np.convolve(v, np.ones(10) / 10, mode="valid")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for key, color, label in (("curve_with_links", LINKS, "with fast links"),
                              ("curve_without_links", NO_LINKS, "without fast links")):
        curves = np.array([smooth(np.array(r[key])) for r in runs])
        x = np.arange(curves.shape[1]) + 10
        for c in curves:
            ax.plot(x, c, color=color, lw=0.7, alpha=0.3)
        ax.plot(x, curves.mean(0), color=color, lw=2)
        ax.text(x[-1] + 5, curves.mean(0)[-1], label, color=color, va="center", fontsize=9)
    ax.axhline(5 / 60, color=GREY, lw=1, ls="--")
    ax.text(5, 5 / 60 + 0.025, "chance", color=GREY, fontsize=8)
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Training episode (10-episode moving average)")
    ax.set_ylabel("Objects found\n(within 2 positions)")
    ax.set_title("Recall levels off by about episode 50, and the fast links add about 30 points")
    save(fig, "recall_over_training.png")


def example_cells():
    saved = pickle.load(open(os.path.join(RESULTS, "moving_seed0.pkl"), "rb"))
    cells = saved["cells"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[3.2, 1], hspace=0.75, wspace=0.12))
    for row, (j, kind, color) in enumerate(((PLACE_CELL, "Place cell", PLACE), (OBJECT_CELL, "Object cell", OBJECT))):
        pos, obj = cells["position_drive"][j], cells["object_drive"][j]
        top = max(pos.max(), obj.max()) * 1.08
        for ax, values, what in ((axes[row, 0], pos, "position"), (axes[row, 1], obj, "object")):
            best = int(values.argmax())
            ax.bar(range(len(values)), values, color=[("#1A1A1A" if i == best else color) for i in range(len(values))],
                   width=0.8)
            ax.set_ylim(0, top)
            ax.set_xlabel(what)
            ax.margins(x=0.01)
        axes[row, 1].set_yticklabels([])
        axes[row, 0].set_ylabel("Drive")
        lab = cells["labels"][j]
        axes[row, 0].set_title(f"{kind}, neuron {j}: {100 * cells['f_obj'][j]:.0f}% of its weight on objects (labelled {lab})")
    fig.suptitle("What two neurons respond to: slow weights times each position's and each object's input pattern",
                 x=0.06, ha="left", fontsize=9, y=1.0)
    save(fig, "example_cells.png")


def recall_check(check):
    modes = [("with links", LINKS), ("no links", NO_LINKS), ("old links", "#C9A0B4")]
    regimes = [("normal", "Everything keeps learning"), ("frozen", "Only the fast links learn")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.26
    for g, (regime, name) in enumerate(regimes):
        for k, (m, color) in enumerate(modes):
            x = g + (k - 1) * w
            mean, seeds = check[regime][m], check[regime]["per_seed"][m]
            ax.bar(x, mean, w * 0.9, color=color, label=m if g == 0 else None)
            ax.scatter([x] * len(seeds), seeds, s=10, color="#1A1A1A", zorder=3)
            ax.text(x, max(mean, max(seeds)) + 0.03, f"{mean:.0%}", ha="center", fontsize=8)
    ax.axhline(5 / 60, color=GREY, lw=1, ls="--")
    ax.set_xlim(-0.5, 1.8)
    ax.text(1.78, 5 / 60 + 0.02, "chance", color=GREY, fontsize=8, ha="right")
    ax.set_xticks(range(len(regimes)), [r[1] for r in regimes])
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", title="Recall", title_fontsize=8, alignment="left")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Objects found\n(within 2 positions)")
    ax.set_title("On new episodes the fast links add about 30 points; links from earlier episodes hurt")
    save(fig, "recall_check.png")


def main():
    os.makedirs(FIGURES, exist_ok=True)
    summary = json.load(open(os.path.join(RESULTS, "summary.json")))
    cell_types(summary)
    recall_over_training(summary)
    example_cells()
    path = os.path.join(RESULTS, "recall_check.json")
    if os.path.exists(path):
        recall_check(json.load(open(path)))
    else:
        print("skipped recall_check.png (run check_recall.py first)")


if __name__ == "__main__":
    main()
