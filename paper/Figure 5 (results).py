"""
Figure 5: recall on 100 new episodes per seed.

Reads results/recall_check.json and results/fixed_recall_check.json, which check_recall.py writes.

    python "paper/Figure 5 (results).py"      -> figures/paper/Figure 5.png
"""
import json

import numpy as np

from paper_style import INK, LINKS, MUTED, NO_LINKS, PAGE_WIDTH, ROOT, panel_letter, save, setup
import matplotlib.pyplot as plt

CHANCE = 5 / 60          # a random guess lands within 2 positions of the answer


def bars(ax, groups, series, width=0.27, *, show_sd=False):
    """groups: x labels. series: [(label, colour, [values per seed] for each group)]."""
    k = len(series)
    for g in range(len(groups)):
        for i, (label, colour, per_group) in enumerate(series):
            vals = np.asarray(per_group[g]) * 100
            x = g + (i - (k - 1) / 2) * width
            ax.bar(x, vals.mean(), width * 0.9, color=colour, label=label if g == 0 else None, zorder=2)
            dots = np.full(len(vals), x)
            top = vals.max()
            if show_sd:
                sd = vals.std(ddof=1)
                ax.errorbar(x, vals.mean(), yerr=sd, fmt="none", ecolor=INK,
                            capsize=3, elinewidth=1, capthick=1, zorder=3)
                dots += width * np.linspace(-.37, -.18, len(vals))
                top = max(top, vals.mean() + sd)
            ax.scatter(dots, vals, s=9, color=INK, zorder=4, lw=0)
            ax.text(x, top + 2.5, f"{vals.mean():.0f}%", ha="center", va="bottom",
                    fontsize=7, color=INK)
    ax.axhline(CHANCE * 100, color=MUTED, lw=0.9, ls="--", zorder=1)
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("objects recalled (%)")
    ax.set_xlim(-0.6, len(groups) - 0.4)


def compare(ax, groups, first, second):
    bars(ax, groups, [
        ("Fast links used at recall", LINKS, [first["with links"], second["with links"]]),
        ("Fast links ignored at recall", NO_LINKS, [first["no links"], second["no links"]]),
    ], width=.36, show_sd=True)
    ax.tick_params(axis="x", labelsize=8, pad=5)


def main():
    setup()
    results = ROOT / "results"
    fixed_path = results / "fixed_recall_check.json"
    if not fixed_path.exists():
        raise SystemExit("results/fixed_recall_check.json is missing: run python check_recall.py first")
    moving = json.loads((results / "recall_check.json").read_text())
    fixed = json.loads(fixed_path.read_text())

    normal = moving["normal"]["per_seed"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 3.2))
    fig.subplots_adjust(left=.09, right=.98, bottom=.26, top=.72, wspace=.26)
    compare(a, ["Object locations change\neach episode", "Object locations\nstay fixed"],
            normal, fixed["normal"]["per_seed"])
    compare(b, ["Slow weights and\nfast links update", "Only fast links update\n(slow weights frozen)"],
            normal, moving["frozen"]["per_seed"])
    a.set_title("Both learning mechanisms active during exploration", pad=8)
    b.set_title("Object locations change each episode", pad=8)
    b.set_ylabel("")
    for ax, letter in zip((a, b), "ab"):
        panel_letter(ax, letter, dx=-.045, dy=1.05)

    fig.suptitle("Recall over 100 new episodes per seed", fontsize=11, weight="bold")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .92),
               ncol=2, handlelength=1.4)
    fig.text(.5, .065, f"Bars show means across {len(normal['with links'])} seeds. Error bars show ±1 SD. Dots show individual seeds. "
             f"The dashed line marks chance ({CHANCE:.1%}).", ha="center", fontsize=8, color=MUTED)
    fig.text(.5, .015, "Recall is correct within two positions. Freezing slow learning holds W, U and θ constant.",
             ha="center", fontsize=8, color=MUTED)
    save(fig, "Figure 5.png")


if __name__ == "__main__":
    main()
