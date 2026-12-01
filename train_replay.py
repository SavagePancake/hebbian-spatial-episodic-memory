"""Re-run the exact seed-0 training (same RNG order as hebb_sim.run) and record per-neuron snapshots."""
import json, base64, sys
import numpy as np
import hebb_sim as hs

c = dict(hs.DEFAULTS); c["seed"] = 0
hs.RHO[0] = c["rho"]
rng = np.random.default_rng(c["seed"])
world = hs.World(c, rng)
net = hs.Net(c, world, rng)
N, L, M, T, E = c["N"], c["L"], c["M"], c["T"], c["E"]
FL = c["g_loc"] * world.F            # L x 36
FO = c["g_obj"] * world.O            # M x 60

# dense candidate snapshot steps (global step count after which to snapshot)
steps = sorted(set([0, 10, 25, 50, 100, 150, 200, 300] + [T * e for e in range(1, 21)] +
                   [T * e for e in range(30, E + 1, 10)]))
snaps = {}

def snap(step, ep):
    W = net.W
    lp = W[:, world.sl_loc] @ FL.T                      # N x L
    op = W[:, world.sl_obj] @ FO.T                      # N x M
    f_loc = (W[:, world.sl_loc] ** 2).sum(1); f_obj = (W[:, world.sl_obj] ** 2).sum(1)
    so = np.sort(op, 1)
    ratio = so[:, -1] / (so[:, -2] + 1e-9)
    snaps[step] = dict(step=step, ep=ep, lp=lp, op=op, f_loc=f_loc, f_obj=f_obj, ratio=ratio,
                       peak=lp.argmax(1), best=op.argmax(1),
                       sharp=(lp.max(1) - lp.mean(1)) / (lp.max(1) + 1e-9))

g = 0
snap(0, 0)
hist = []
for e in range(E):
    lay = world.new_layout()
    pos, acts = world.walk(T)
    last_seen = {}
    net.ytr[:] = 0
    for t in range(T):
        p, a = pos[t], acts[t]
        o = lay.get(int(p))
        x = world.x(p, a, o)
        y = net.ff(x)
        net.learn_step(x, y, p, a, o is not None, learn_ff=True)
        if o is not None:
            last_seen[o] = (t, int(p), int(a))
        g += 1
        if g in steps:
            snap(g, e + (t + 1) / T)
    if last_seen:
        hist.append((e, hs.probe(net, world, last_seen, rng)["rec"]["acc2"]))

# confirm this is the same network the explorer uses
m = json.load(open("explorer/model.json"))
Wm = np.array(m["W"]).reshape(N, -1)
print("max |W - explorer W| =", np.abs(np.round(net.W, 4) - Wm).max())

def classify(s, thr):
    cls = np.full(N, 2)
    cls[s["f_loc"] > 0.5] = 0
    cls[(s["f_obj"] > 0.5) & (s["ratio"] > thr)] = 1
    return cls

if "--explore" in sys.argv:
    s0, sf = snaps[0], snaps[T * E]
    print("init f_obj q:", np.quantile(s0["f_obj"], [.05, .5, .95]).round(2), "ratio q:", np.quantile(s0["ratio"], [.5, .95, .99, 1]).round(2))
    fo = sf["f_obj"] > 0.5
    print("final f_obj>0.5:", fo.sum(), "ratio min/median among them:", sf["ratio"][fo].min().round(2), np.median(sf["ratio"][fo]).round(2))
    for thr in [1.5, 1.8, 2.0]:
        print("thr", thr, "init object-class count:", (classify(s0, thr) == 1).sum(), "final:", (classify(sf, thr) == 1).sum())
    for st in steps:
        cl = classify(snaps[st], 1.8)
        print(f"step {st:6d} ep {snaps[st]['ep']:6.2f} | place {np.sum(cl==0):3d} object {np.sum(cl==1):3d} unspec {np.sum(cl==2):3d} | median sharp {np.median(snaps[st]['sharp']):.2f}")

if "--export" in sys.argv:
    frame_eps = [0, 25 / T, 50 / T, 100 / T, 200 / T, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 30, 40, 50, 60, 80, 100, 130, 160, 200, 250, 300, 350, 400]
    fsteps = [int(round(e * T)) for e in frame_eps]
    lmax = max(snaps[s]["lp"].max() for s in fsteps); omax = max(snaps[s]["op"].max() for s in fsteps)
    buf = bytearray(); frames = []
    for s in fsteps:
        sn = snaps[s]; cl = classify(sn, 1.8)
        frames.append(dict(step=s, ep=round(sn["ep"], 3), counts=[int(np.sum(cl == k)) for k in range(3)]))
        for i in range(N):
            rec = [int(cl[i]), int(sn["peak"][i]), int(sn["best"][i]),
                   int(round(255 * sn["f_loc"][i])), int(round(255 * sn["f_obj"][i]))]
            rec += [int(round(255 * v / lmax)) for v in sn["lp"][i]] + [int(round(255 * v / omax)) for v in sn["op"][i]]
            buf += bytes(rec)
    out = dict(N=N, L=L, M=M, T=T, E=E, rec=5 + L + M, frames=frames, data=base64.b64encode(bytes(buf)).decode(),
               acc=[round(a, 3) for _, a in hist], acc_ep=[int(e) for e, _ in hist])
    s = json.dumps(out, separators=(",", ":"))
    open("explorer/replay.json", "w").write(s)
    print("replay.json bytes", len(s), "| frames", len(frames), [f["counts"] for f in frames][:6], "...", frames[-1]["counts"])
