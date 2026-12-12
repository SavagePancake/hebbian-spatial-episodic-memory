"""
Figure 1: the world. The ring track in the first training episode of seed 0: where the
six objects are and the agent's last 25 steps.

    python "paper/Figure 1 (world).py"      -> figures/paper/Figure 1.png
"""
import numpy as np

from paper_style import INK, MUTED, OBJECT, RULE, save, setup
import matplotlib.pyplot as plt
from config import Config
from network import MemoryNetwork
from world import World

TRAIL = 25            # how many recent steps of the walk to draw


def angle(p, n):
    """Position p on the ring -> angle, with position 0 at the top, increasing clockwise."""
    return np.pi / 2 - 2 * np.pi * np.asarray(p) / n


def xy(p, n, r):
    a = angle(p, n)
    return r * np.cos(a), r * np.sin(a)


def first_episode(seed=0):
    """The layout and walk of the first training episode, drawn in the same order as train.py."""
    cfg = Config(seed=seed)
    rng = np.random.default_rng(seed)
    world = World(cfg, rng)
    MemoryNetwork(cfg, rng)                       # uses the random numbers the network uses at the start
    layout = world.new_layout()
    positions = world.walk()
    return cfg, world, layout, positions


def main(seed=0):
    setup()
    cfg, _, layout, positions = first_episode(seed)
    n = cfg.n_positions
    t = next(t for t in range(TRAIL, len(positions)) if int(positions[t]) in layout)
    here = int(positions[t])
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.set_aspect("equal")
    ax.axis("off")
    ring = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(ring), np.sin(ring), color=RULE, lw=1, zorder=1)
    px, py = xy(np.arange(n), n, 1.0)
    ax.scatter(px, py, s=4, color=MUTED, zorder=2, lw=0)
    near_object = {p for p in range(n) if min(min(abs(p - q), n - abs(p - q)) for q in layout) <= 2}
    for p in range(0, n, 10):                                  # position numbers, skipped next to objects
        if p not in near_object:
            x, y = xy(p, n, 1.14)
            ax.text(x, y, str(p), ha="center", va="center", fontsize=7, color=MUTED)
    for p, m in layout.items():                                # objects
        x, y = xy(p, n, 1.0)
        ax.scatter(x, y, s=46, marker="s", color=OBJECT, edgecolor="white", lw=0.8, zorder=4)
        lx, ly = xy(p, n, 1.12)
        side = np.cos(angle(p, n))                            # label outward: right of the ring or left of it
        ha = "left" if side > 0.3 else "right" if side < -0.3 else "center"
        va = "center" if ha != "center" else ("bottom" if ly > 0 else "top")
        ax.text(lx, ly, f"object {m}", ha=ha, va=va, fontsize=7, color=INK)
    # the agent's recent path, drawn just inside the track, step by step
    steps = positions[t - TRAIL:t + 1]
    unwrapped = np.concatenate([[steps[0]], steps[0] + np.cumsum(((np.diff(steps) + n // 2) % n) - n // 2)])
    tx, ty = xy(unwrapped, n, 0.86)
    ax.plot(tx, ty, color=INK, lw=1.2, alpha=0.55, zorder=3, solid_capstyle="round")
    ax.scatter(tx[-1], ty[-1], s=40, color=INK, zorder=5)
    ax.annotate("", xy=xy(here, n, 0.97), xytext=(tx[-1], ty[-1]),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, mutation_scale=8), zorder=5)
    lx, ly = xy(here, n, 0.55)
    ax.text(lx, ly, "agent", ha="center", va="center", fontsize=8, color=INK)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.35, 1.35)

    ax.set_title(f"{n}-position ring, episode 1", loc="left", pad=10)
    save(fig, "Figure 1.png")


if __name__ == "__main__":
    main()
