"""
Figure: the location fingerprint. Every position on the ring gets its own pattern over the
36 location inputs (6 wavelengths x 6 phases, like grid cells), and nearby positions get
similar patterns.

(a) All 60 fingerprints: one column per position, one row per location input.
(b) The fingerprint of one position as 36 bars, grouped by wavelength.
(c) How similar that fingerprint is to the fingerprint of every other position.

    python paper/fig_fingerprint.py      -> figures/paper/fig_fingerprint.png
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from paper_style import INK, MUTED, PAGE_WIDTH, PLACE, panel_letter, save, setup
from config import Config
from world import make_location_code

POSITION = 20          # the position shown in (b) and (c), boxed in (a)


def main():
    setup()
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["mathtext.fontset"] = "stix"
    cfg = Config()
    code = make_location_code(cfg)                     # (60 positions, 36 inputs), each row length 1
    n_pos, n_in = code.shape
    n_ph = cfg.grid_phases
    blues = LinearSegmentedColormap.from_list("white_to_place", ["#FFFFFF", PLACE])

    fig = plt.figure(figsize=(PAGE_WIDTH, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], width_ratios=[1, 1], hspace=0.62, wspace=0.32)

    # (a) every position's fingerprint
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(code.T, aspect="auto", cmap=blues, vmin=0, vmax=code.max(), interpolation="nearest",
                   extent=(-0.5, n_pos - 0.5, n_in - 0.5, -0.5))
    for k in range(1, len(cfg.grid_periods)):          # white gaps between the six wavelength groups
        ax.axhline(k * n_ph - 0.5, color="white", lw=2)
    ax.add_patch(Rectangle((POSITION - 0.5, -0.5), 1, n_in, fill=False, edgecolor=INK, lw=1.2, clip_on=False, zorder=5))
    ax.text(POSITION, -1.2, f"position {POSITION}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_yticks([k * n_ph + (n_ph - 1) / 2 for k in range(len(cfg.grid_periods))],
                  [f"every {p}" for p in cfg.grid_periods])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(range(0, n_pos, 10))
    ax.set_xlabel("position on the ring")
    ax.set_ylabel(f"location input ({n_in})")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    # ax.set_title(f"Every position has its own fingerprint: {len(cfg.grid_periods)} wavelengths "
    #              f"× {n_ph} phases = {n_in} inputs", loc="left", pad=16)

    ax.set_title(f"Fingerprint of all 60 Locations", loc="left", pad=16)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("input value", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    panel_letter(ax, "a", dx=-0.09, dy=1.06)

    # (b) one fingerprint as bars, grouped by wavelength
    ax = fig.add_subplot(gs[1, 0])
    gap = 1.5
    x = np.array([k * (n_ph + gap) + j for k in range(len(cfg.grid_periods)) for j in range(n_ph)])
    ax.bar(x, code[POSITION], width=0.8, color=PLACE)
    ax.set_xticks([k * (n_ph + gap) + (n_ph - 1) / 2 for k in range(len(cfg.grid_periods))],
                  [str(p) for p in cfg.grid_periods])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("wavelength group (positions)")
    ax.set_ylabel("input value")
    ax.set_ylim(0, code.max() * 1.08)
    ax.set_title(f"Fingerprint of position {POSITION}", loc="left")
    panel_letter(ax, "b", dx=-0.2, dy=1.04)

    # (c) similarity of that fingerprint to every position's
    ax = fig.add_subplot(gs[1, 1])
    similarity = code @ code[POSITION]                 # rows have length 1, so this is the cosine
    ax.axvline(POSITION, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.plot(np.arange(n_pos), similarity, color=PLACE, lw=1.5, marker="o", ms=2.5, zorder=2)
    ax.set_xticks(range(0, n_pos, 10))
    ax.set_xlim(-1, n_pos)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("position on the ring")
    ax.set_ylabel("cosine similarity")
    ax.set_title(f"Cosine Similarity with Position 20", loc="left")
    panel_letter(ax, "c", dx=-0.2, dy=1.04)

    save(fig, "fig_fingerprint.png")
    far = np.abs((np.arange(n_pos) - POSITION + n_pos // 2) % n_pos - n_pos // 2) >= 10
    print(f"similarity to position {POSITION}: neighbours {similarity[POSITION - 1]:.2f} and "
          f"{similarity[POSITION + 1]:.2f}; 10 or more positions away at most {similarity[far].max():.2f}")


if __name__ == "__main__":
    main()
