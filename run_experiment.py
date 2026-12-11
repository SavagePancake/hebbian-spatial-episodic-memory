"""
The main experiment: train networks, label their neurons, and report recall.

Two conditions, 3 seeds each:
    moving   objects are shuffled to new spots every episode   (the main run)
    fixed    the same layout every episode                    (control)

    python run_experiment.py                      # everything (6 networks, about 3 minutes)
    python run_experiment.py --seeds 0            # one seed only
    python run_experiment.py --conditions moving  # main run only

Writes results/summary.json and one results/<condition>_seed<k>.pkl per network
(the trained network, saved right after training, and its cell labels).
"""
import argparse
import copy
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np

from cells import count, measure_cells
from config import Config
from train import train

CONDITIONS = {"moving": dict(objects_move=True), "fixed": dict(objects_move=False)}
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def run_one(job):
    condition, seed = job
    cfg = Config(seed=seed, **CONDITIONS[condition])
    net, world, history = train(cfg)
    trained = copy.deepcopy((net, world))                 # keep the network as it was at the end of training
    cells = measure_cells(net, world)                     # 30 test episodes, slow weights frozen
    with open(os.path.join(RESULTS, f"{condition}_seed{seed}.pkl"), "wb") as f:
        pickle.dump(dict(net=trained[0], world=trained[1], history=history, cells=cells), f)
    last100 = history[-100:]
    labels = cells["labels"]
    checks = dict(place_field_stability=float(np.median(cells["stability"][labels == "place"])),
                  object_selectivity=float(np.median(cells["object_selectivity"][labels == "object"]))
                  if (labels == "object").any() else None)
    return dict(condition=condition, seed=seed, counts=count(labels), checks=checks,
                recall_with_links=float(np.mean([h["with_links"] for h in last100])),
                recall_without_links=float(np.mean([h["without_links"] for h in last100])),
                curve_with_links=[h["with_links"] for h in history],
                curve_without_links=[h["without_links"] for h in history])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    jobs = [(c, s) for c in args.conditions for s in args.seeds]
    print(f"Training {len(jobs)} networks (about 30 s each)...")
    with Pool(min(args.workers, len(jobs))) as pool:
        runs = pool.map(run_one, jobs)

    print("\nCell types and recall (recall = answer within 2 positions, last 100 training episodes)\n")
    print(f"{'':10s}{'seed':>6s}{'place':>8s}{'object':>8s}{'mixed':>8s}{'silent':>8s}"
          f"{'recall':>10s}{'no links':>10s}")
    for c in args.conditions:
        rows = [r for r in runs if r["condition"] == c]
        for r in rows:
            n = r["counts"]
            print(f"{c:10s}{r['seed']:6d}{n['place']:8d}{n['object']:8d}{n['mixed']:8d}{n['silent']:8d}"
                  f"{r['recall_with_links']:10.0%}{r['recall_without_links']:10.0%}")
        mean = {k: np.mean([r["counts"][k] for r in rows]) for k in ("place", "object", "mixed", "silent")}
        print(f"{c:10s}{'mean':>6s}{mean['place']:8.1f}{mean['object']:8.1f}{mean['mixed']:8.1f}{mean['silent']:8.1f}"
              f"{np.mean([r['recall_with_links'] for r in rows]):10.0%}"
              f"{np.mean([r['recall_without_links'] for r in rows]):10.0%}\n")
    print(f"Chance (a random guess within 2 positions): {5 / 60:.0%}")
    moving = [r for r in runs if r["condition"] == "moving"]
    if moving:
        print("\nDo the labels match how the neurons fire? (objects moving, median over cells, mean over seeds)")
        print(f"  place cells:  firing map in odd vs even test episodes correlates at "
              f"{np.mean([r['checks']['place_field_stability'] for r in moving]):.2f}")
        print(f"  object cells: {np.mean([r['checks']['object_selectivity'] for r in moving]):.0%} "
              f"of their object-driven firing goes to one object")

    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(runs, f)
    print(f"Saved {os.path.join('results', 'summary.json')} and one .pkl per network.")


if __name__ == "__main__":
    main()
