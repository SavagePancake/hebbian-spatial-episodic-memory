"""Figures for the Hebbian spatial / episodic split experiment."""
import pickle, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C_SP, C_OBJ, C_MIX, C_SIL = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"   # slots 1-3 + neutral
SEQ = LinearSegmentedColormap.from_list("seqblue", [SURF, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
CLS_COL = {"spatial": C_SP, "object": C_OBJ, "mixed": C_MIX, "silent": C_SIL}
CLS_LAB = {"spatial": "Spatial (place) cells", "object": "Object cells", "mixed": "Mixed / conjunctive", "silent": "Silent"}
CHANCE = 5 / 60   # P(|error| <= 2) for a random guess on a 60-position ring

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})

d = pickle.load(open("results/results.pkl", "rb"))
R = d["results"]
by = collections.defaultdict(list)
for r in R:
    by[r["name"]].append(r)
names = list(d["conditions"].keys())
main = by["main (objects shuffled)"][0]


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------- Figure 1: do the neurons split? ----------------
fig = plt.figure(figsize=(13, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.9, 1.25], wspace=0.38)

ax = fig.add_subplot(gs[0])
cls = main["cls"]
act = cls != "silent"
f_obj_all = np.zeros(len(cls)); f_obj_all[act] = main["f_obj"]
for k in ["spatial", "mixed", "object"]:
    m = cls == k
    ax.scatter(main["stab"][m], f_obj_all[m], s=22, c=CLS_COL[k], edgecolor=SURF, lw=0.8,
               label=f"{CLS_LAB[k]} ({m.sum()})", zorder=3)
ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
ax.set_xlabel("Place-field stability across episodes (split-half r)")
ax.set_ylabel("Share of input weight from object stream")
ax.set_title("a  Each neuron's tuning (main condition)", loc="left")
ax.legend(loc="upper right", fontsize=9, handletextpad=0.3)
ax.set_ylim(-0.03, 1.0)
ygrid(ax)

ax = fig.add_subplot(gs[1])
bins = np.linspace(0, 1, 26)
bottom = np.zeros(len(bins) - 1)
for k in ["spatial", "mixed", "object"]:
    vals = np.concatenate([r["f_obj"][r["cls"][r["cls"] != "silent"] == k] for r in by["main (objects shuffled)"]])
    counts, edges = np.histogram(vals, bins)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.bar(centers, counts / 3, bottom=bottom, width=(edges[1] - edges[0]) - 0.008, color=CLS_COL[k], zorder=3)
    bottom += counts / 3
ax.set_ylim(0.3, None)
ax.set_yscale("log")
ax.set_xlabel("Share of input weight from object stream")
ax.set_ylabel("Neurons per network (log scale)")
ax.set_title("b  Two separate populations", loc="left")
ax.annotate("place cells", xy=(0.03, 200), xytext=(0.18, 200), color=INK2, fontsize=9, va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("object cells", xy=(0.6, 12), xytext=(0.68, 60), color=INK2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ygrid(ax)

ax = fig.add_subplot(gs[2])
order = ["spatial", "object", "mixed", "silent"]
short = {"main (objects shuffled)": "Main:\nobjects move", "fixed object layout": "Objects\nnever move",
         "no objects": "No\nobjects", "equal-usage homeostasis": "Strict\nhomeostasis",
         "no novelty boost": "No novelty\nboost", "strong object input": "Strong\nobject input"}
y = np.arange(len(names))[::-1]
left = np.zeros(len(names))
for k in order:
    vals = np.array([np.mean([r["counts"].get(k, 0) for r in by[n]]) / 400 * 100 for n in names])
    ax.barh(y, vals, left=left, color=CLS_COL[k], height=0.62, label=CLS_LAB[k],
            edgecolor=SURF, lw=1.5, zorder=3)
    for yi, l, v in zip(y, left, vals):
        if v >= 7:
            ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if k in ("spatial", "object") else INK)
    left += vals
ax.set_yticks(y); ax.set_yticklabels([short[n] for n in names], fontsize=9)
ax.set_xlim(0, 100); ax.set_xlabel("% of the 400 neurons (mean of 3 seeds)")
ax.set_title("c  What decides the split", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=4, fontsize=8.5, handlelength=1, columnspacing=0.9)
for s in ("left",):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig("figures/fig1_split.png", dpi=170, bbox_inches="tight")
plt.close(fig)


# ---------------- Figure 2: what the two populations do ----------------
fig = plt.figure(figsize=(13, 4.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.8, 1.2], wspace=0.35)

ax = fig.add_subplot(gs[0])
sp = np.flatnonzero(main["cls"] == "spatial")
rm = main["ratemap"][:, sp]
rm = rm / (rm.max(0, keepdims=True) + 1e-12)
o = np.argsort(main["place_center"][sp])
ax.imshow(rm[:, o].T, aspect="auto", cmap=SEQ, interpolation="nearest", vmin=0, vmax=1)
ax.set_xlabel("Position on track"); ax.set_ylabel(f"Place cells, sorted by peak (n={len(sp)})")
ax.set_title("a  Place cells tile the track", loc="left")
ax.set_yticks([])

ax = fig.add_subplot(gs[1])
ob = np.flatnonzero(main["cls"] == "object")
resp = main["obj_resp"][:, ob]                 # objects x cells (feedforward drive to object-only input)
resp = np.clip(resp, 0, None); resp = resp / (resp.max(0, keepdims=True) + 1e-12)
o = np.lexsort((-resp.max(0), resp.argmax(0)))
im = ax.imshow(resp[:, o].T, aspect="auto", cmap=SEQ, interpolation="nearest", vmin=0, vmax=1)
ax.set_xlabel("Object identity"); ax.set_ylabel(f"Object cells, sorted (n={len(ob)})")
ax.set_xticks(range(12)); ax.set_xticklabels([str(i) for i in range(12)], fontsize=8)
ax.set_yticks([])
ax.set_title("b  Object cells: one object each", loc="left")

gsr = gs[2].subgridspec(4, 1, hspace=0.25)
rb = main["rebind"]
for i, ep in enumerate(rb["eps"]):
    ax = fig.add_subplot(gsr[i])
    po = ep["obj_proj"] / (ep["obj_proj"].max() + 1e-12)
    ps = ep["place_proj"] / (ep["place_proj"].max() + 1e-12)
    x = np.arange(len(po))
    ax.plot(x, ps, color=C_SP, lw=2, label=f"a place cell (field at {rb['place_center']})")
    ax.plot(x, po, color=C_OBJ, lw=2, label=f"object {rb['target']}'s cells")
    ax.axvline(ep["true_loc"], color=INK, lw=1, ls=(0, (2, 2)))
    ax.text(ep["true_loc"] + 0.8, 1.0, "object's location this episode" if i == 0 else "", fontsize=7.5, color=INK2, va="top")
    ax.text(-0.5, 0.78, f"ep {i+1}", fontsize=8, color=INK2, ha="left")
    ax.set_ylim(0, 1.15); ax.set_xlim(-1, 60); ax.set_yticks([])
    if i < 3:
        ax.set_xticklabels([])
    if i == 0:
        ax.set_title("c  Where their recurrent links point, episode by episode", loc="left")
ax.set_xlabel("Position the links decode to")
ax.legend(*fig.axes[-4].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.75), ncol=2, fontsize=8.5, handlelength=1.5)
fig.savefig("figures/fig2_tuning.png", dpi=170, bbox_inches="tight")
plt.close(fig)


# ---------------- Figure 3: can it answer the query? ----------------
fig = plt.figure(figsize=(13, 4.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.25)

ax = fig.add_subplot(gs[0])
def smooth(v, w=25):
    k = np.ones(w) / w
    return np.convolve(v, k, mode="valid")
for key, col, lab in (("acc_rec", C_SP, "With fast recurrent binding"), ("acc_ff", C_OBJ, "Feedforward only (binding removed)")):
    curves = np.array([smooth(r[key]) for r in by["main (objects shuffled)"]])
    xx = np.arange(curves.shape[1]) + 12
    ax.plot(xx, curves.mean(0), color=col, lw=2, label=lab)
    ax.fill_between(xx, curves.min(0), curves.max(0), color=col, alpha=0.12, lw=0)
ax.axhline(CHANCE, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.text(395, CHANCE + 0.02, "chance", ha="right", fontsize=8.5, color=INK2)
ax.set_ylim(0, 1); ax.set_xlim(0, 400)
ax.set_xlabel("Training episode"); ax.set_ylabel("Queries answered within ±2 positions")
ax.set_title("a  Object → location recall while learning (main)", loc="left")
ax.legend(loc="upper left", fontsize=9)
ygrid(ax)

ax = fig.add_subplot(gs[1])
conds = [n for n in names if n != "no objects"]
xpos = np.arange(len(conds))
wbar = 0.36
for j, (key, col, lab) in enumerate((("acc_rec", C_SP, "With fast recurrent binding"), ("acc_ff", C_OBJ, "Feedforward only"))):
    vals = np.array([[np.nanmean(r[key][-100:]) for r in by[n]] for n in conds])
    ax.bar(xpos + (j - 0.5) * (wbar + 0.02), vals.mean(1), width=wbar, color=col, label=lab, zorder=3)
    for xi, vrow in zip(xpos, vals):
        ax.scatter(np.full(3, xi + (j - 0.5) * (wbar + 0.02)), vrow, s=10, color=INK, zorder=4, lw=0)
ax.axhline(CHANCE, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.set_xticks(xpos); ax.set_xticklabels([short[n] for n in conds], fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Queries within ±2 positions (last 100 episodes)")
ax.set_title("b  Recall by condition (bars = mean, dots = 3 seeds)", loc="left")
ax.legend(loc="upper right", fontsize=9)
ygrid(ax)
fig.savefig("figures/fig3_recall.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved")
