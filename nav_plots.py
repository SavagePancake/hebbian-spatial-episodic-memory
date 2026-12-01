import json, pickle
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nav

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#b9b8b2"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})
d = pickle.load(open("results/nav_eval.pkl", "rb")); R = d["res"]
evo = {k: json.load(open(f"results/evolved_{k}.json")) for k in ["sr", "mf"]}
env = nav.Env(); L = env.L
def ygrid(ax): ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
def smooth(v, w=150): return np.convolve(v, np.ones(w) / w, mode="valid")

# ---------- Figure 1: learning curves ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(wspace=0.22))
lines = [("sr_evolved_oracle", C3, "Predictive map, evolved, perfect memory"), ("sr_evolved", C1, "Predictive map, evolved, real recall"),
         ("sr_hand", C4, "Predictive map, hand-set start"), ("mf_evolved", C2, "Reward-only learner, evolved"),
         ("mf_hand", "#e9a27f", "Reward-only learner, hand-set"), ("random", C5, "Random moves")]
for key, ax, lab in [("eff", axes[0], "Efficiency (shortest path ÷ steps taken; 0 if not reached)"), ("dir_ok", axes[1], "First move goes the shorter way")]:
    for name, col, txt in lines:
        cur = np.array([smooth(R[name][s][key]) for s in R[name]])
        x = np.arange(cur.shape[1]) + 75
        ax.plot(x, cur.mean(0), color=col, lw=2, label=txt)
        ax.fill_between(x, cur.min(0), cur.max(0), color=col, alpha=0.12, lw=0)
    ax.set_xlabel("Trial (12 per episode, 300 held-out episodes)"); ax.set_ylabel(lab); ax.set_ylim(0, 1); ygrid(ax)
axes[1].axhline(1 / 3, color=MUTED, ls=(0, (3, 3)), lw=1); axes[1].text(3550, 1 / 3 + 0.02, "chance (3 actions)", ha="right", fontsize=8.5, color=INK2)
axes[0].set_title("a  Getting to the cued object", loc="left"); axes[1].set_title("b  Choosing the right direction", loc="left")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=3, fontsize=9)
fig.savefig("figures/nav_fig1_learning.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 2: evolution ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw=dict(wspace=0.22))
for ax, k, title in [(axes[0], "sr", "a  Evolving the predictive-map learner"), (axes[1], "mf", "b  Evolving the reward-only learner")]:
    lg = evo[k]["log"]; g = [e["gen"] for e in lg[1:]]
    ax.plot(g, [e["best"] for e in lg[1:]], color=C1, lw=2, marker="o", ms=4, label="best in generation")
    ax.plot(g, [e["mean"] for e in lg[1:]], color=C5, lw=2, label="population mean")
    ax.plot(g, [e["dir"] for e in lg[1:]], color=C2, lw=1.5, ls=(0, (4, 2)), label="best's first move right way (2nd half of life)")
    ax.axhline(lg[0]["best"], color=MUTED, ls=(0, (3, 3)), lw=1); ax.text(g[-1], lg[0]["best"] - 0.06, "hand-set starting point", ha="right", fontsize=8.5, color=INK2)
    ax.set_xlabel("Generation"); ax.set_ylabel("Lifetime efficiency (fitness)"); ax.set_ylim(0, 1); ax.set_title(title, loc="left"); ygrid(ax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
axes[0].legend(loc="lower right", fontsize=9)
fig.savefig("figures/nav_fig2_evolution.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 3: direction maps ----------
def sr_map(rec, oracle=True):
    M, T = rec["M"].astype(float), rec["T"].astype(float); p = rec["p"]; Y = env.Ycur
    out = np.zeros((L, L))
    for g in range(L):
        yg = Y[g]; gv = M.T @ yg; gn = yg @ yg; vg = abs(gv @ yg)
        for c in range(L):
            if c == g: out[c, g] = np.nan; continue
            q = [p["w_r"] * (T[a] @ Y[c]) @ yg / gn + (T[a] @ Y[c]) @ gv / vg for a in range(3)]
            out[c, g] = np.argmax(q)
    return out
def mf_map(rec, seed):
    rng = np.random.default_rng(seed); D = env.F.shape[1]
    Ac = rng.standard_normal((env.Z, D)); Ag = rng.standard_normal((env.Z, D))
    Hc = Ac @ env.F.T; G = env.F / np.linalg.norm(env.F, axis=1, keepdims=True); Hg = rec["p"]["goal_gain"] * (G @ Ag.T)
    out = np.zeros((L, L)); k = rec["k"]
    for g in range(L):
        for c in range(L):
            if c == g: out[c, g] = np.nan; continue
            h = np.maximum(Hc[:, c], 0) * np.maximum(Hg[g], 0)
            z = h >= np.partition(h, -k)[-k]
            out[c, g] = np.argmax(rec["W"][:, z].mean(1))
    return out
def correctness(m):
    c = np.full(m.shape, np.nan)
    for s in range(L):
        for g in range(L):
            if s == g: continue
            fwd = (g - s) % L
            if fwd == L // 2: c[s, g] = 0.5 if m[s, g] != 1 else 0; continue
            want = 2 if fwd < L // 2 else 0
            c[s, g] = 1.0 if m[s, g] == want else 0.0
    return c
s0 = sorted(R["sr_evolved_oracle"])[0]
srm = sr_map(R["sr_evolved_oracle"][s0]); mfm = mf_map(R["mf_evolved_oracle"][s0], s0)
cmap = ListedColormap([C2, "#d9d8d3", C1])
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw=dict(wspace=0.18))
for ax, m, title in [(axes[0], srm, "a  Predictive map (evolved)"), (axes[1], mfm, "b  Reward-only learner (evolved)")]:
    ax.imshow(m, cmap=cmap, vmin=0, vmax=2, interpolation="nearest", origin="lower")
    acc = np.nanmean(correctness(m))
    ax.set_title(f"{title}\nfirst move correct for {100 * acc:.0f}% of (start, goal) pairs", loc="left", fontsize=10.5)
    ax.set_xlabel("Goal position"); ax.set_ylabel("Current position")
    ax.plot([0, 59], [0, 59], color=INK, lw=0.6); ax.plot([0, 29], [30, 59], color=INK, lw=0.6, ls=(0, (2, 2))); ax.plot([30, 59], [0, 29], color=INK, lw=0.6, ls=(0, (2, 2)))
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C1, label="moves right (+1)"), Patch(color=C2, label="moves left (−1)"), Patch(color="#d9d8d3", label="stays")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=9.5)
fig.text(0.5, -0.09, "Correct answer: right (blue) when the goal is 1-29 positions ahead, i.e. the band just right of the solid diagonal; left (orange) everywhere else. Dashed lines: goal exactly opposite, either way is fine.\nPerfect goal information, end of a held-out lifetime.",
         ha="center", fontsize=9, color=INK2)
fig.savefig("figures/nav_fig3_direction_maps.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("SR map correct:", np.nanmean(correctness(srm)).round(3), "| MF map correct:", np.nanmean(correctness(mfm)).round(3),
      "| MF map action shares L/S/R:", [round(float(np.nanmean(mfm == a)), 2) for a in range(3)])

# ---------- breakdown: real recall right vs wrong ----------
t = 2 * 300 * 12 // 3
for name in ["sr_evolved", "mf_evolved"]:
    rs = R[name]
    ok = np.concatenate([rs[s]["rec_ok"][t:] for s in rs]) > 0.5
    eff = np.concatenate([rs[s]["eff"][t:] for s in rs]); suc = np.concatenate([rs[s]["succ"][t:] for s in rs])
    print(f"{name}: recall correct ({ok.mean():.2f} of trials) -> efficiency {eff[ok].mean():.2f}, success {suc[ok].mean():.2f} | recall wrong -> efficiency {eff[~ok].mean():.2f}, success {suc[~ok].mean():.2f}")
