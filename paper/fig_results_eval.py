"""Grouped recall comparisons on 100 new episodes per seed.

Run python paper/fig_results_eval.py after run_experiment.py and check_recall.py.
"""
import json

from paper_style import LINKS, MUTED, NO_LINKS, PAGE_WIDTH, ROOT, panel_letter, save, setup
import matplotlib.pyplot as plt
from fig_results import CHANCE, bars


def compare(ax, groups, first, second):
    bars(ax, groups, [
        ("Fast links used at recall", LINKS, [first["with links"], second["with links"]]),
        ("Fast links ignored at recall", NO_LINKS, [first["no links"], second["no links"]]),
    ], width=.36, show_sd=True)
    ax.tick_params(axis="x", labelsize=8, pad=5)


def main():
    setup()
    results = ROOT / "results"
    moving = json.loads((results / "recall_check.json").read_text())
    fixed_path = results / "fixed_recall_check.json"
    if fixed_path.exists():
        fixed = json.loads(fixed_path.read_text())
    else:
        from fig_results_new import evaluate_fixed
        fixed = evaluate_fixed()
        fixed_path.write_text(json.dumps(fixed, indent=2) + "\n")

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
    save(fig, "fig_results_eval.png")


if __name__ == "__main__":
    main()
