"""
Do the fast links really help recall? A tougher test on brand-new episodes.

Takes each trained network from the main run (results/moving_seed<k>.pkl, saved right after
training), gives it 100 new episodes, and after each one asks about every object it saw,
three ways:
    with links       normal recall
    no links         the cue only, fast links ignored
    old links        recall with the links as they were BEFORE this episode
                     (do the links have to come from this episode?)

It does this twice on the same episodes:
    normal           everything keeps learning, as in training
    frozen           slow weights W, thresholds and decoder U frozen; only the fast links learn
                     (how much can the fast links do on their own?)

Then it runs the same test on the networks trained with objects that never move
(results/fixed_seed<k>.pkl), for Figure 5a.

    python check_recall.py           # needs run_experiment.py to have been run first
                                     # -> results/recall_check.json, results/fixed_recall_check.json
"""
import copy
import json
import os
import pickle

import numpy as np

from train import where_is
from world import ring_distance

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODES = ("with links", "no links", "old links")


def test_on_new_episodes(net, world, episodes, slow):
    """Returns one row per question: (episode, steps since the object was last seen, error for each mode)."""
    cfg = net.cfg
    rows = []
    for e, (layout, positions) in enumerate(episodes):
        links_before = net.R.copy()
        last_seen = {}
        net.start_episode()
        for t, position in enumerate(positions):
            obj = layout.get(int(position))
            net.step(world.input(position, obj), position, obj is not None, slow=slow)
            if obj is not None:
                last_seen[obj] = (t, int(position))
        for obj, (t, true_position) in last_seen.items():
            errors = {}
            errors["with links"] = where_is(net, world, obj, use_links=True)
            errors["no links"] = where_is(net, world, obj, use_links=False)
            links_now, net.R = net.R, links_before
            errors["old links"] = where_is(net, world, obj, use_links=True)
            net.R = links_now
            rows.append(dict(episode=e, age=cfg.steps_per_episode - 1 - t,
                             **{m: int(ring_distance(p, true_position, cfg.n_positions)) for m, p in errors.items()}))
    return rows


def per_episode_accuracy(rows, mode):
    """Fraction of questions answered within 2 positions, for each episode that had questions."""
    episodes = sorted({r["episode"] for r in rows})
    return np.array([np.mean([r[mode] <= 2 for r in rows if r["episode"] == e]) for e in episodes])


def main(seeds=(0, 1, 2), n_episodes=100):
    results = {"normal": [], "frozen": []}
    for seed in seeds:
        saved = pickle.load(open(os.path.join(RESULTS, f"moving_seed{seed}.pkl"), "rb"))
        net0, world = saved["net"], saved["world"]
        world.rng = np.random.default_rng(10_000 + seed)          # episodes never seen in training
        episodes = []
        for _ in range(n_episodes):
            layout = world.new_layout()
            episodes.append((layout, world.walk()))
        for regime, slow in (("normal", True), ("frozen", False)):
            rows = test_on_new_episodes(copy.deepcopy(net0), world, episodes, slow)
            results[regime].append(rows)

    print(f"Recall within 2 positions on {n_episodes} new episodes x {len(seeds)} seeds "
          f"(chance {5 / 60:.0%})\n")
    print(f"{'':10s}" + "".join(f"{m:>13s}" for m in MODES))
    summary = {}
    for regime, per_seed in results.items():
        acc = {m: np.concatenate([per_episode_accuracy(rows, m) for rows in per_seed]) for m in MODES}
        summary[regime] = {m: float(acc[m].mean()) for m in MODES}
        summary[regime]["per_seed"] = {m: [float(per_episode_accuracy(rows, m).mean()) for rows in per_seed] for m in MODES}
        print(f"{regime:10s}" + "".join(f"{acc[m].mean():13.1%}" for m in MODES))
        diff = acc["with links"] - acc["no links"]
        rng = np.random.default_rng(0)
        boot = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        summary[regime]["gain_from_links"] = [float(diff.mean()), float(lo), float(hi)]
        summary[regime]["episodes_links_better_same_worse"] = [int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())]
        print(f"{'':10s}links add {diff.mean():.1%} (95% CI {lo:.1%} to {hi:.1%}); "
              f"better / same / worse in {(diff > 0).sum()} / {(diff == 0).sum()} / {(diff < 0).sum()} episodes")

    print("\nNormal regime, by how long ago the object was last seen:")
    rows = [r for per_seed in results["normal"] for r in per_seed]
    summary["by_age"] = {}
    for lo, hi in ((0, 50), (51, 150), (151, 299)):
        sel = [r for r in rows if lo <= r["age"] <= hi]
        a, b = np.mean([r["with links"] <= 2 for r in sel]), np.mean([r["no links"] <= 2 for r in sel])
        summary["by_age"][f"{lo}-{hi}"] = dict(with_links=float(a), no_links=float(b), n=len(sel))
        print(f"  {lo:3d}-{hi:3d} steps ago: {a:.0%} with links, {b:.0%} without  ({len(sel)} questions)")

    with open(os.path.join(RESULTS, "recall_check.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\nSaved results/recall_check.json")


def check_fixed(seeds=(0, 1, 2), n_episodes=100):
    """The same test on the networks trained with objects that never move."""
    scores = {regime: {"per_seed": {"with links": [], "no links": []}} for regime in ("normal", "frozen")}
    for seed in seeds:
        saved = pickle.load(open(os.path.join(RESULTS, f"fixed_seed{seed}.pkl"), "rb"))
        net0, world = saved["net"], saved["world"]
        assert not world.cfg.objects_move
        world.rng = np.random.default_rng(10_000 + seed)          # same episode seeds as the moving test
        episodes = [(world.new_layout(), world.walk()) for _ in range(n_episodes)]
        for regime, slow in (("normal", True), ("frozen", False)):
            rows = test_on_new_episodes(copy.deepcopy(net0), world, episodes, slow)
            for mode, values in scores[regime]["per_seed"].items():
                values.append(float(per_episode_accuracy(rows, mode).mean()))

    print(f"\nObjects that never move, {n_episodes} new episodes x {len(seeds)} seeds")
    for regime, result in scores.items():
        print(f"{regime:10s}" + "".join(f"{m:>13s} {np.mean(v):6.1%}" for m, v in result["per_seed"].items()))
    with open(os.path.join(RESULTS, "fixed_recall_check.json"), "w") as f:
        f.write(json.dumps(scores, indent=2) + "\n")
    print("Saved results/fixed_recall_check.json")


if __name__ == "__main__":
    main()
    check_fixed()
