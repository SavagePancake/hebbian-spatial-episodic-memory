"""
Rebuild every result and figure from the same trained networks, so that results/, the
figures and the numbers quoted in the paper all agree.

    python make_everything.py                  # reuse the trained networks in results/*.pkl
    python make_everything.py --retrain        # train all six networks again first (slow)
    python make_everything.py --figures-only   # redraw paper figures from the saved JSON and NPZ files

Steps, in order:
  1. run_experiment.py   six trained networks (results/*.pkl) and results/summary.json
                         (only with --retrain, or when a network file is missing)
  2. check_recall.py     results/recall_check.json and results/fixed_recall_check.json
  3. export_cells.py     results/figure4_weights.npz for Figure 4
     make_figures.py     the four diagnostic plots in figures/
  4. paper/Figure 1-5 and paper/table_parameters.py   -> figures/paper/
  5. prints the numbers the paper quotes, read from the files above

The trained networks are not in git (.gitignore). A network trained on another machine can
differ slightly, so after --retrain, copy the printed numbers into the paper again.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NETWORKS = [RESULTS / f"{condition}_seed{seed}.pkl" for condition in ("moving", "fixed") for seed in (0, 1, 2)]
PAPER_SCRIPTS = sorted((ROOT / "paper").glob("Figure *.py")) + [ROOT / "paper" / "table_parameters.py"]


def run(script):
    print(f"\n=== {script.relative_to(ROOT)} ===", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def mean(values):
    return float(np.mean(values))


def print_numbers():
    summary = json.loads((RESULTS / "summary.json").read_text())
    recall = json.loads((RESULTS / "recall_check.json").read_text())
    fixed = json.loads((RESULTS / "fixed_recall_check.json").read_text())

    print("\n=== Numbers for the paper ===")
    print("Cell types out of 400 (mean over seeds; per seed in brackets)")
    for condition in ("moving", "fixed"):
        runs = sorted((r for r in summary if r["condition"] == condition), key=lambda r: r["seed"])
        parts = []
        for kind in ("place", "object", "mixed", "silent"):
            per_seed = [r["counts"][kind] for r in runs]
            parts.append(f"{kind} {mean(per_seed):.1f} {per_seed}")
        print(f"  {condition:7s} " + ", ".join(parts))

    pct = lambda x: f"{100 * x:.1f}%"
    print("\nRecall within 2 positions, 100 new episodes per seed (chance 8.3%)")
    for regime, label in (("normal", "all learning on"), ("frozen", "slow weights frozen")):
        r = recall[regime]
        gain, lo, hi = r["gain_from_links"]
        print(f"  objects move, {label:19s}: with links {pct(r['with links'])}, without {pct(r['no links'])}, "
              f"old links {pct(r['old links'])}; links add {100 * gain:.1f} points (95% CI {100 * lo:.1f} to {100 * hi:.1f})")
    for regime, label in (("normal", "all learning on"), ("frozen", "slow weights frozen")):
        per_seed = fixed[regime]["per_seed"]
        print(f"  objects fixed, {label:18s}: with links {pct(mean(per_seed['with links']))}, "
              f"without {pct(mean(per_seed['no links']))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--retrain", action="store_true", help="train all six networks again first")
    modes.add_argument("--figures-only", action="store_true", help="skip training and recall tests")
    args = parser.parse_args()

    missing = [p.name for p in NETWORKS if not p.exists()]
    if args.retrain or (missing and not args.figures_only):
        if missing and not args.retrain:
            print(f"Trained networks missing ({', '.join(missing)}), so training them first.")
        run(ROOT / "run_experiment.py")
    if not args.figures_only:
        run(ROOT / "check_recall.py")
        run(ROOT / "export_cells.py")
        run(ROOT / "make_figures.py")
    for script in PAPER_SCRIPTS:
        run(script)
    print_numbers()


if __name__ == "__main__":
    main()
