"""
Figure 1: emergence of spatial and object-selective neurons.

(a) What the 400 memory neurons became, with objects moving every episode and with objects fixed
    (mean over the three seeds).
(b) Each cell's share of slow weight on the object inputs, cells ranked by that share, silent
    cells last (moving objects, seed 0).
(c) One place cell's drive from each position.
(d) One object cell's drive from each object.
(e) The place cells' drive from each position, sorted by preferred position: their fields tile the ring.
(f) Every cell's mean firing while each object was in view, in the same cell order as (b).

Panels (b) and (f) follow paper/fig_object_responses.py. Panels (c)-(e) use the drive each
input alone produces through the slow weights. Panel (f) replays the 30 test episodes from the
saved network, so it takes a few seconds.

    python paper/fig_emergence.py            -> figures/paper/fig_emergence.png
    python paper/fig_emergence.py --seed 1   (the seed shown in b-f)
"""
import argparse
import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Patch

from paper_style import INK, MUTED, OBJECT, PAGE_WIDTH, PLACE, ROOT, panel_letter, save, setup
from cells import OBJECT_MIN, PLACE_MAX, label, record_activity, weight_shares

COLOURS = {"place": PLACE, "object": OBJECT, "mixed": "#8056A3", "silent": MUTED}
SEEDS = (0, 1, 2)
PLACE_CELL, OBJECT_CELL = 264, 384           # the example cells; replaced if their label differs


def load(condition, seed):
    with (ROOT / "results" / f"{condition}_seed{seed}.pkl").open("rb") as f:
        return pickle.load(f)


def object_responses(saved):
    """Mean firing of every cell on the steps when each object was in view, over the same
    30 test episodes that labelled the cells (as in fig_object_responses.py)."""
    net, world = saved["net"], saved["world"]
    firing, _, objects = record_activity(net, world, n_episodes=30)
    mean = firing.mean(axis=0)
    _, share = weight_shares(net)
    types = label(mean, share)
    np.testing.assert_array_equal(types, saved["cells"]["labels"])
    response = np.array([firing[objects == o].mean(axis=0) for o in range(net.cfg.n_objects_total)])
    return response, share, types


def pick(cells, kind, preferred):
    """The example cell: `preferred` if it has the right label, else the most selective cell of that kind."""
    if cells["labels"][preferred] == kind:
        return preferred
    idx = np.flatnonzero(cells["labels"] == kind)
    score = cells["stability"] if kind == "place" else cells["object_selectivity"]
    return int(idx[np.nanargmax(score[idx])])


def main(seed):
    setup()
    runs = {c: [load(c, s) for s in SEEDS] for c in ("moving", "fixed")}
    saved = runs["moving"][seed]
    cells = saved["cells"]
    response, share, types = object_responses(saved)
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
            n = np.mean([np.sum(run["cells"]["labels"] == kind) for run in runs[cond]])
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
    ax.set_title("Object vs place cell split", loc="left")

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
    ax.set_title("Place fields tile the ring", loc="left")
    panel_letter(ax, "e", dx=-0.42, dy=1.04)

    # (f) every cell's response to every object, same order as (b)
    ax = fig.add_subplot(row3[0])
    image = ax.imshow(response[:, order], aspect="auto", interpolation="nearest", cmap="magma_r",
                      norm=PowerNorm(0.5, vmin=0, vmax=response.max()),
                      extent=(0.5, len(order) + 0.5, len(response) - 0.5, -0.5))
    for kind, colour in COLOURS.items():
        mask = types[order] == kind
        if not mask.any():
            continue
        lo, hi = rank[mask].min() - 0.5, rank[mask].max() + 0.5
        ax.axvspan(lo, hi, ymin=1.015, ymax=1.06, color=colour, clip_on=False, lw=0)
        if lo > 0.5:
            ax.axvline(lo, color=INK, lw=0.6)
    ax.set_yticks(range(len(response)))
    ax.set_xticks([1, 100, 200, 300, 400])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("cells, in the same order as (b)")
    ax.set_ylabel("object")
    ax.set_title("Firing while each object is in view", loc="left", pad=9)
    cbar = fig.colorbar(image, cax=fig.add_subplot(row3[1]))
    cbar.set_label("mean firing", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    panel_letter(ax, "f", dx=-0.07, dy=1.08)

    save(fig, "fig_emergence.png")

    # numbers for the caption
    for cond in ("moving", "fixed"):
        means = {k: np.mean([np.sum(r["cells"]["labels"] == k) for r in runs[cond]]) for k in COLOURS}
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
    sel = response[:, obj].max(0) / response[:, obj].sum(0)
    print(f"  object cells: median share of their firing on their best object {np.median(sel):.2f}; "
          f"objects that are some object cell's best: {len(set(np.argmax(response[:, obj], 0).tolist()))} of 12")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
