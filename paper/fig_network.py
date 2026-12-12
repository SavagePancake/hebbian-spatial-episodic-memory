"""
Figure: the network at one time step.

Inputs (location and object) -> slow weights W -> memory layer -> decoder U -> output positions.
Only a few neurons of each layer are drawn. Filled circles are active at this step: the inputs
that are on, the memory neurons that fire, and the output position that wins. Coloured lines are
the slow weights from active inputs to firing neurons; pink arcs are the fast links R written
between neurons that fire together; black lines are the decoder votes for the winning position.

    python paper/fig_network.py      -> figures/paper/fig_network.png
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

from paper_style import INK, LINKS, OBJECT, PAGE_WIDTH, PLACE, save, setup
from config import Config

IDLE_EDGE = "#8C8C8C"      # outline of a neuron that is not active
FAINT = "#E3E3E3"          # connections that carry nothing at this step
R_IN, R_MEM = 0.075, 0.095 # neuron radii in inches (the axes are drawn 1 unit = 1 inch)

# which neurons are active at the step drawn
LOC_ON, OBJ_ON = {1, 2}, {0, 2}      # of the 4 location and 4 object inputs drawn
FIRING = [2, 5, 9, 12]              # of the 15 memory neurons drawn
ANSWER = 1                          # of the 6 output positions drawn


def layout():
    """Where each neuron sits, in inches."""
    x_in, x_mem, x_out = 1.2, 3.6, 6.0
    loc_y = [2.38, 2.16, 1.94, 1.58]
    obj_y = [1.24, 1.02, 0.80, 0.44]
    centre, ring = np.array([x_mem, 1.42]), 0.70
    angles = np.linspace(0, 2 * np.pi, 11, endpoint=False) + 0.3
    mem = [centre + ring * np.array([np.cos(a), np.sin(a)]) for a in angles]
    mem += [centre + np.array(v) for v in [(-0.25, 0.2), (0.28, 0.14), (-0.05, -0.27), (0.08, 0.36)]]
    out_y = [2.36, 2.11, 1.86, 1.61, 1.04, 0.79]
    return x_in, x_mem, x_out, loc_y, obj_y, mem, out_y


def vdots(ax, x, y, gap=0.055, r=0.014):
    """Three dots meaning 'more neurons here'."""
    for dy in (-gap, 0, gap):
        ax.add_patch(Circle((x, y + dy), r, color=INK, zorder=6))


def main():
    setup()                                          # Times New Roman, from paper_style.py
    cfg = Config()
    x_in, x_mem, x_out, loc_y, obj_y, mem, out_y = layout()

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 2.95))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, PAGE_WIDTH)
    ax.set_ylim(0, 2.95)
    ax.set_aspect("equal")
    ax.axis("off")

    inputs = [(x_in, y, PLACE, i in LOC_ON) for i, y in enumerate(loc_y)] + \
             [(x_in, y, OBJECT, i in OBJ_ON) for i, y in enumerate(obj_y)]
    outputs = [(x_out, y) for y in out_y]

    # W: every input reaches every memory neuron; drawn strongly from active inputs to firing neurons
    for x, y, colour, on in inputs:
        for i, m in enumerate(mem):
            strong = on and i in FIRING
            ax.plot([x + R_IN, m[0]], [y, m[1]], color=colour if strong else FAINT,
                    lw=0.9 if strong else 0.35, alpha=0.85 if strong else 1, zorder=2 if strong else 1)

    # U: every memory neuron reaches every output; drawn strongly from firing neurons to the answer
    for i, m in enumerate(mem):
        for j, (x, y) in enumerate(outputs):
            strong = i in FIRING and j == ANSWER
            ax.plot([m[0], x - R_IN], [m[1], y], color=INK if strong else FAINT,
                    lw=0.9 if strong else 0.35, zorder=2 if strong else 1)

    # R: fast links join the neurons that fire together
    for k, a in enumerate(FIRING):
        for b in FIRING[k + 1:]:
            ax.add_patch(FancyArrowPatch(mem[a], mem[b], connectionstyle="arc3,rad=0.22", arrowstyle="-",
                                         color=LINKS, lw=1.3, zorder=3))

    # neurons
    for x, y, colour, on in inputs:
        ax.add_patch(Circle((x, y), R_IN, facecolor=colour if on else "white", edgecolor=colour, lw=1.0, zorder=4))
    for i, m in enumerate(mem):
        on = i in FIRING
        ax.add_patch(Circle(m, R_MEM, facecolor=INK if on else "white", edgecolor=INK if on else IDLE_EDGE,
                            lw=0.9, zorder=4))
    for j, (x, y) in enumerate(outputs):
        ax.add_patch(Circle((x, y), R_IN, facecolor=INK if j == ANSWER else "white", edgecolor=INK,
                            lw=0.9, zorder=4))
    vdots(ax, x_in, np.mean(loc_y[2:]))
    vdots(ax, x_in, np.mean(obj_y[2:]))
    vdots(ax, x_out, np.mean(out_y[3:5]))

    # labels
    for x, head in [(x_in, f"Input ({cfg.n_inputs})"), (x_mem, f"Memory layer ({cfg.n_neurons})"),
                    (x_out, f"Output ({cfg.n_positions})")]:
        ax.text(x, 2.72, head, ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    ax.text(x_in - 0.2, np.mean(loc_y), f"Location\n({cfg.n_location_inputs})", ha="right", va="center",
            fontsize=9, fontweight="bold", color=PLACE, linespacing=1.2)
    ax.text(x_in - 0.2, np.mean(obj_y), f"Object\n({cfg.object_inputs})", ha="right", va="center",
            fontsize=9, fontweight="bold", color=OBJECT, linespacing=1.2)
    for x, label, colour in [(2.3, r"$W$  slow weights", INK), (x_mem, r"$R$  fast links", LINKS),
                             (4.95, r"$U$  decoder", INK)]:
        ax.text(x, 0.1, label, ha="center", va="center", fontsize=10, color=colour)

    save(fig, "fig_network.png")


if __name__ == "__main__":
    main()
