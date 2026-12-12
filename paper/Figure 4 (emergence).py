"""Figure 4. End-of-training weights and the distribution of cell classes.
Run after export_cells.py or use the included reference data.
The 30 frozen walks supply only the silent-cell check for this figure.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from paper_style import INK, MUTED, OBJECT, PAGE_WIDTH, PLACE, ROOT, panel_letter, save, setup
from cells import OBJECT_MIN, PLACE_MAX, label

COLOURS = {"place": PLACE, "object": OBJECT, "mixed": "#8056A3", "silent": MUTED}
SEEDS = (0, 1, 2)
PLACE_CELL, OBJECT_CELL = 264, 384           # the example cells; replaced if their label differs


def load(condition, seed):
    prefix = f"{condition}_seed{seed}_"
    with np.load(ROOT / "results" / "figure4_weights.npz", allow_pickle=False) as data:
        W, mean = data[prefix + "W"], data[prefix + "mean"]
        objects, locations = data[prefix + "objects"], data["locations"]
    spatial, weights = W[:, :locations.shape[1]], W[:, locations.shape[1]:]
    share = (weights**2).sum(axis=1)
    # One row for each object, one column for each memory neuron.
    # Different object codes may use some of the same six input channels.
    magnitude = np.stack([np.linalg.norm(weights[:, code > 0], axis=1) for code in objects])
    assert (np.count_nonzero(objects, axis=1) == 6).all()
    assert np.all(magnitude**2 <= share[None, :] + 1e-12)
    return dict(labels=label(mean, share), share=share, magnitude=magnitude,
                position_drive=spatial @ locations.T, object_drive=weights @ objects.T)


def pick(cells, kind, preferred):
    if cells["labels"][preferred] == kind:
        return preferred
    idx = np.flatnonzero(cells["labels"] == kind)
    drive = cells["position_drive" if kind == "place" else "object_drive"]
    return int(idx[np.argmax(drive[idx].max(axis=1))])


def main(seed):
    setup()
    runs = {c: [load(c, s) for s in SEEDS] for c in ("moving", "fixed")}
    cells = runs["moving"][seed]
    magnitude, share, types = cells["magnitude"], cells["share"], cells["labels"]
    order = np.lexsort((share, types == "silent"))          # by object weight, silent cells last
    rank = np.arange(1, len(order) + 1)

    fig = plt.figure(figsize=(PAGE_WIDTH, 6.9))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.15, 1.25], hspace=0.62)
    row1 = outer[0].subgridspec(1, 2, width_ratios=[1, 1.25], wspace=0.42)
    row2 = outer[1].subgridspec(1, 3, wspace=0.5)
    row3 = outer[2].subgridspec(1, 2, width_ratios=[1, 0.018], wspace=0.02)

    fig.legend([Patch(color=c) for c in COLOURS.values()], [k for k in COLOURS], ncol=4,
               loc="lower left", bbox_to_anchor=(0.11, 0.925), handlelength=1.0, columnspacing=1.6, fontsize=8)

    # (a) what the neurons became, both conditions
    ax = fig.add_subplot(row1[0])
    rows = [("moving", "Objects move\nevery episode"), ("fixed", "Objects never\nmove (control)")]
    for r, (cond, _) in enumerate(rows):
        left = 0.0
        for kind, colour in COLOURS.items():
            n = np.mean([np.sum(run["labels"] == kind) for run in runs[cond]])
            if n > 0:
                ax.barh(r, n, left=left, height=0.62, color=colour, edgecolor="white", lw=0.8)
                if n >= 30:
                    ax.text(left + n / 2, r, f"{n:.0f}", ha="center", va="center", fontsize=8, color="white")
            left += n
    ax.set_yticks(range(len(rows)), [name for _, name in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 400)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("memory neurons")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    # ax.set_title("Object cells form only when objects move", loc="left")
    ax.set_title("Cell types after training", loc="left")

    panel_letter(ax, "a", dx=-0.42, dy=1.04)

    # (b) object weight of every cell, ranked
    ax = fig.add_subplot(row1[1])
    for kind, colour in COLOURS.items():
        mask = types[order] == kind
        if not mask.any():
            continue
        lo, hi = rank[mask].min() - 0.5, rank[mask].max() + 0.5
        ax.axvspan(lo, hi, color=colour, alpha=0.09, lw=0)
        ax.scatter(rank[mask], 100 * share[order[mask]], color=colour, s=3, lw=0, zorder=3)
    for cut in (PLACE_MAX, OBJECT_MIN):
        ax.axhline(100 * cut, ls="--", color=MUTED, lw=0.7)
        ax.text(1.01, 100 * cut, f"{cut:.0%}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.set_xlim(0.5, len(order) + 0.5)
    ax.set_ylim(-3, 100)
    ax.set_xticks([1, 100, 200, 300, 400])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("cells, ranked by object weight")
    ax.set_ylabel("object weight (%)")
    # ax.set_title(f"Weight on object inputs (seed {seed})", loc="left")
    ax.set_title(f"Weight on object inputs", loc="left")

    panel_letter(ax, "b", dx=-0.17, dy=1.04)

    # (c) one place cell
    pc = pick(cells, "place", PLACE_CELL)
    ax = fig.add_subplot(row2[0])
    ax.plot(np.arange(60), cells["position_drive"][pc], color=PLACE, lw=1.4)
    ax.set_xlim(0, 59)
    ax.set_xticks([0, 20, 40, 59])
    ax.set_xlabel("position on the ring")
    ax.set_ylabel("drive from input")
    ax.set_title(f"A place cell (#{pc})", loc="left")
    panel_letter(ax, "c", dx=-0.36, dy=1.04)

    # (d) one object cell
    oc = pick(cells, "object", OBJECT_CELL)
    drive = cells["object_drive"][oc]
    best = int(np.argmax(drive))
    ax = fig.add_subplot(row2[1])
    ax.bar(np.arange(12), drive, width=0.7, color=[OBJECT if i == best else "#F3CFA6" for i in range(12)])
    ax.set_xticks([0, 3, 6, 9, 11])
    ax.set_xlabel("object")
    ax.set_ylabel("drive from input")
    ax.set_title(f"An object cell (#{oc})", loc="left")
    panel_letter(ax, "d", dx=-0.36, dy=1.04)

    # (e) place fields tile the ring
    place = np.flatnonzero(cells["labels"] == "place")
    fields = cells["position_drive"][place]
    fields = (fields - fields.min(1, keepdims=True)) / np.ptp(fields, axis=1, keepdims=True)
    fields = fields[np.argsort(np.argmax(fields, axis=1))]
    ax = fig.add_subplot(row2[2])
    blues = LinearSegmentedColormap.from_list("white_to_place", ["#FFFFFF", PLACE])
    ax.imshow(fields, aspect="auto", cmap=blues, interpolation="nearest", extent=(-0.5, 59.5, len(place), 0))
    ax.set_xticks([0, 20, 40, 59])
    ax.set_yticks([1, 100, 200, len(place)])
    ax.set_xlabel("position on the ring")
    ax.set_ylabel(f"place cells ({len(place)}), sorted")
    ax.set_title("Spatial input drive", loc="left")
    panel_letter(ax, "e", dx=-0.42, dy=1.04)

    # (f) per-object weight magnitude, same order as (b)
    ax = fig.add_subplot(row3[0])
    image = ax.imshow(magnitude[:, order], aspect="auto", interpolation="nearest", cmap="magma_r",
                      vmin=0, vmax=1,
                      extent=(0.5, len(order) + 0.5, len(magnitude) - 0.5, -0.5))
    for kind, colour in COLOURS.items():
        mask = types[order] == kind
        if not mask.any():
            continue
        lo, hi = rank[mask].min() - 0.5, rank[mask].max() + 0.5
        ax.axvspan(lo, hi, ymin=1.015, ymax=1.06, color=colour, clip_on=False, lw=0)
        if lo > 0.5:
            ax.axvline(lo, color=INK, lw=0.6)
    ax.set_yticks(range(len(magnitude)))
    ax.set_xticks([1, 100, 200, 300, 400])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("cells, in the same order as (b)")
    ax.set_ylabel("object")
    ax.set_title("Weight magnitude for each object at the end of training", loc="left", pad=9)
    cbar = fig.colorbar(image, cax=fig.add_subplot(row3[1]))
    cbar.set_label("$\\|w_{i,S_c}\\|_2$", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    panel_letter(ax, "f", dx=-0.07, dy=1.08)

    save(fig, "Figure 4.png")

    # numbers for the caption
    for cond in ("moving", "fixed"):
        means = {k: np.mean([np.sum(r["labels"] == k) for r in runs[cond]]) for k in COLOURS}
        print(cond, "mean counts:", {k: round(float(v), 1) for k, v in means.items()})
    print(f"seed {seed}:", {k: int(np.sum(types == k)) for k in COLOURS})
    for k in ("place", "mixed", "object"):
        s = share[types == k]
        print(f"  {k} object weight: {100 * s.min():.0f}-{100 * s.max():.0f}% (median {100 * np.median(s):.0f}%)")
    second = np.sort(drive)[-2]
    print(f"  place cell #{pc} peaks at position {int(np.argmax(cells['position_drive'][pc]))}; "
          f"object cell #{oc} prefers object {best}, {drive[best] / second:.1f}x the next object")
    peaks = np.argmax(cells["position_drive"][place], axis=1)
    print(f"  place-cell peaks cover {len(set(peaks.tolist()))} of 60 positions")
    obj = types == "object"
    peak = magnitude[:, obj].max(axis=0)
    print("Median peak object weight magnitude:", np.median(peak))
    print("Median second largest:", np.median(np.sort(magnitude[:, obj], axis=0)[-2]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
