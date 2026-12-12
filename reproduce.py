"""Rebuild paper figures in a separate directory without modifying the reference results."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="retrain all six networks first")
    args = parser.parse_args()
    out = ROOT / ("rerun" if args.train else "replot")
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    for src in ROOT.glob("*.py"):
        shutil.copy2(src, out / src.name)
    shutil.copytree(ROOT / "paper", out / "paper", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    if not args.train:
        for name in ("figure4_weights.npz", "recall_check.json",
                     "fixed_recall_check.json", "summary.json"):
            shutil.copy2(ROOT / "results" / name, out / "results" / name)
    env = dict(os.environ, MPLBACKEND="Agg", VECLIB_MAXIMUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    mode = "--retrain" if args.train else "--figures-only"
    subprocess.run([sys.executable, "make_everything.py", mode], cwd=out,
                   env=env, check=True)
    print("Figures saved in", out / "figures" / "paper")


if __name__ == "__main__":
    main()
