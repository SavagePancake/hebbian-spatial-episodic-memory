import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})
D = pickle.load(open("results/pi_results.pkl", "rb")); R, CONDS = D["res"], D["conds"]
L = 60
def ygrid(ax): ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)

# ---------- Figure 1: example traces (true vs believed position) ----------
show = [("Dark, no slips, no landmarks", "Dark, moves never slip, no landmarks"),
        ("Dark, slips, no landmarks", "Dark, 10% of moves slip, no landmarks"),
        ("Dark, slips, 4 landmarks", "Dark, 10% of moves slip, landmarks at 0, 15, 30, 45")]
fig, axes = plt.subplots(len(show), 1, figsize=(12, 7.2), sharex=True, gridspec_kw=dict(hspace=0.35))
for ax, (key, title) in zip(axes, show):
    r = R[key][sorted(R[key])[0]]
    tt, te, seen = np.array(r["tr_true"]), np.array(r["tr_est"]), np.array(r["tr_seen"])
    err = (te - tt + L // 2) % L - L // 2
    x = np.arange(len(err))
    ax.axhspan(-2, 2, color=C3, alpha=0.10, lw=0)
    ax.plot(x, err, color=C1, lw=1.8, label="believed minus true position")
    for s in x[seen]:
        ax.axvline(s, color=C2, lw=0.8, alpha=0.7)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(-16, 16); ax.set_ylabel("Error (positions)")
    ax.set_title(title, loc="left", fontsize=10.5); ygrid(ax)
axes[-1].set_xlabel("Step of the exploration walk (one episode)")
axes[0].plot([], [], color=C2, lw=1.5, label="saw its location (landmark or start)")
axes[0].fill_between([], [], [], color=C3, alpha=0.2, label="within ±2 positions")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.45), ncol=3, fontsize=9)
fig.savefig("figures/pi_fig1_traces.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 2: drift vs steps since last sighting ----------
fig, ax = plt.subplots(figsize=(8.5, 4.4))
groups = [("Path integration, moves never slip", ["Dark, no slips, no landmarks"], C3),
          ("Path integration, 10% of moves slip", [k for k in CONDS if k.startswith("Dark, slips")], C1),
          ("No path integration", ["No path integration, 4 landmarks"], C2)]
bins = np.arange(0, 181, 10)
for lab, keys, col in groups:
    e = np.concatenate([R[k][s]["err"] for k in keys for s in R[k]]); s_ = np.concatenate([R[k][s]["since"] for k in keys for s in R[k]])
    m = [e[(s_ >= lo) & (s_ < lo + 10)].mean() if np.sum((s_ >= lo) & (s_ < lo + 10)) > 50 else np.nan for lo in bins]
    ax.plot(bins + 5, m, color=col, lw=2, marker="o", ms=4, label=lab)
ax.axhline(15, color=MUTED, ls=(0, (3, 3)), lw=1); ax.text(178, 15.6, "random guessing", ha="right", fontsize=8.5, color=INK2)
ax.set_xlabel("Steps since the agent last saw where it was"); ax.set_ylabel("Mean position error (positions)")
ax.set_ylim(0, 24); ax.legend(loc="center right", fontsize=9); ygrid(ax)
ax.set_title("How fast the internal position estimate drifts in the dark", loc="left")
fig.savefig("figures/pi_fig2_drift.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 3: conditions ----------
order = list(CONDS)
short = {"Lit (sees location every step)": "Lit", "Dark, no slips, no landmarks": "Dark,\nno slips,\n0 landmarks",
         "Dark, slips, no landmarks": "Dark,\nslips,\n0 landmarks", "Dark, slips, 1 landmark": "Dark,\nslips,\n1 landmark",
         "Dark, slips, 2 landmarks": "Dark,\nslips,\n2 landmarks", "Dark, slips, 4 landmarks": "Dark,\nslips,\n4 landmarks",
         "Dark, slips, 8 landmarks": "Dark,\nslips,\n8 landmarks", "No path integration, 4 landmarks": "No path\nintegration,\n4 landmarks"}
mets = [("Knows where it is (estimate within ±2)", lambda r: np.mean(r["err"] <= 2), C1),
        ("Recalls the object within ±2 of its true spot", lambda r: r["rec_ok"].mean(), C2),
        ("Navigation efficiency", lambda r: r["eff"].mean(), C3)]
fig, ax = plt.subplots(figsize=(13, 4.8))
xs = np.arange(len(order)); wb = 0.26
for j, (lab, f, col) in enumerate(mets):
    vals = np.array([[f(R[k][s]) for s in R[k]] for k in order])
    ax.bar(xs + (j - 1) * (wb + 0.02), vals.mean(1), width=wb, color=col, label=lab, zorder=3)
    for xi, v in zip(xs, vals):
        ax.scatter(np.full(len(v), xi + (j - 1) * (wb + 0.02)), v, s=8, color=INK, zorder=4, lw=0)
ax.set_xticks(xs); ax.set_xticklabels([short[k] for k in order], fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Fraction (bars: mean of 3 runs, dots: runs)"); ygrid(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9.5)
ax.set_title("What each condition costs", loc="left")
fig.savefig("figures/pi_fig3_conditions.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("saved")
