"""Train the main model (seed 0) and export everything the browser explorer needs, plus a Python reference
episode the browser must reproduce exactly."""
import json, copy
import numpy as np
import hebb_sim as hs

r = hs.run(dict(seed=0))
net, w, c, cfg = r["net"], r["world"], r["cells"], r["cfg"]
N, L, M = cfg["N"], cfg["L"], cfg["M"]

# round for export, then rebuild a net from the rounded values so the reference test uses exactly what the page gets
W = np.round(net.W, 4); theta = np.round(net.theta, 4)
U = np.round(net.U, 5); V = np.round(net.V, 5)
Rf = net.R.copy(); Rf[Rf < 5e-4] = 0; Rf = np.round(Rf, 3)
ii, jj = np.nonzero(Rf)

t = copy.deepcopy(net)
t.W, t.theta, t.U, t.V, t.R = W.copy(), theta.copy(), U.copy(), V.copy(), Rf.copy()

# reference episode: fixed walk + layout, feedforward frozen, fast links learning
rng = np.random.default_rng(123)
layout = {3: 7, 14: 2, 25: 10, 33: 0, 44: 5, 52: 9}
T = cfg["T"]
pos = np.empty(T, int); acts = np.empty(T, int)
p, a = 20, 2
for k in range(T):
    if rng.random() > cfg["p_repeat"]:
        a = int(rng.integers(3))
    p = (p + (a - 1)) % L
    pos[k], acts[k] = p, a
t.ytr[:] = 0
seen = {}
for k in range(T):
    o = layout.get(int(pos[k]))
    x = w.x(int(pos[k]), int(acts[k]), o)
    y = t.ff(x)
    t.learn_step(x, y, int(pos[k]), int(acts[k]), o is not None, learn_ff=False)
    if o is not None:
        seen[o] = int(pos[k])

def recall_trace(net_, xc, beta):
    d = net_.W @ xc
    y = hs.kwta(d - net_.theta, cfg["k"])
    tr = [net_.decode(y)[0]]
    for it in range(cfg["n_iter"]):
        rec = net_.R @ y / (y.sum() + 1e-9)
        y = hs.kwta(cfg["gamma"] * d + beta * rec - net_.theta, cfg["k"])
        tr.append(net_.decode(y)[0])
    return tr, y

expect = []
for o, loc in sorted(seen.items()):
    tr, y = recall_trace(t, w.x(None, None, o), cfg["beta"])
    trf, _ = recall_trace(t, w.x(None, None, o), 0.0)
    expect.append(dict(obj=int(o), loc=loc, iters=tr, ff=trf[-1], active=np.flatnonzero(y).tolist()))
    print(f"obj {o} at {loc}: recall {tr[-1]} (iters {tr}) | ff-only {trf[-1]}")

cls_code = {"spatial": 0, "object": 1, "mixed": 2, "silent": 3}
out = dict(
    N=N, k=cfg["k"], L=L, M=M, beta=cfg["beta"], n_iter=cfg["n_iter"], gamma=cfg["gamma"],
    eta_R=cfg["eta_R"], lam=cfg["lam_trace"], p_repeat=cfg["p_repeat"], T=T,
    g=dict(loc=cfg["g_loc"], act=cfg["g_act"], obj=cfg["g_obj"]),
    D=[w.D_loc, 3, w.D_obj],
    F=w.F.tolist(), O=w.O.tolist(),
    W=W.ravel().tolist(), theta=theta.tolist(), U=U.ravel().tolist(), V=V.ravel().tolist(),
    R=dict(i=ii.tolist(), j=jj.tolist(), v=Rf[ii, jj].tolist()),
    cells=dict(cls=[cls_code[s] for s in c["cls"]], center=c["place_center"].tolist(),
               best=c["best_obj"].tolist(), f_loc=np.round(c["f_loc"], 3).tolist(),
               f_act=np.round(c["f_act"], 3).tolist(), f_obj=np.round(c["f_obj"], 3).tolist(),
               stab=np.round(c["stab"], 3).tolist(), ori=np.round(c["ori"], 3).tolist(),
               sel=np.round(c["obj_sel"], 3).tolist(), rate=np.round(c["mean"], 4).tolist()),
    test=dict(pos=pos.tolist(), act=acts.tolist(), layout=[[k_, v_] for k_, v_ in layout.items()],
              expect=expect, Rsum=float(t.R.sum())),
)
s = json.dumps(out, separators=(",", ":"))
open("explorer/model.json", "w").write(s)
print("model.json bytes:", len(s), "| R nonzeros:", len(ii), "| Rsum after test", round(float(t.R.sum()), 4))
print("classes:", {k_: int(np.sum(c['cls'] == k_)) for k_ in cls_code})
