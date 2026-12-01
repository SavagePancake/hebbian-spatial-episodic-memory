"""Recall of the trained seed-0 network with its feedforward weights frozen (as in the browser explorer).

1. Recall over 300 fresh layouts, counting only objects the agent passed (~60% within 2 positions).
2. Move one object of the explorer's starting layout to the farthest free spot, walk again, and recall it.
"""
import copy, os, pickle
import numpy as np
import hebb_sim as hs

CACHE = "results/seed0_net.pkl"
if os.path.exists(CACHE):
    d = pickle.load(open(CACHE, "rb"))
else:
    r = hs.run(dict(seed=0))
    d = dict(net=r["net"], world=r["world"], cfg=r["cfg"])
    pickle.dump(d, open(CACHE, "wb"))
net, w, cfg = d["net"], d["world"], d["cfg"]
L = cfg["L"]
rd = lambda a, b: hs.ring_dist(a, b, L)


def recall(t, o):
    return t.decode(t.recall(w.x(None, None, o)))[0]


t = copy.deepcopy(net); hits = []
for ep in range(300):
    lay = w.new_layout()
    seen, _ = hs.run_episode(t, w, lay, learn_ff=False)
    hits += [rd(recall(t, o), p) <= 2 for o, (_, p, _) in seen.items()]
print(f"frozen recall of passed objects, 300 layouts: {np.mean(hits):.3f}")

base = {3: 7, 14: 2, 25: 10, 33: 0, 44: 5, 52: 9}          # the explorer's starting layout (position -> object)
for o_move in base.values():
    res = []
    for k in range(20):
        t = copy.deepcopy(net); lay = dict(base)
        hs.run_episode(t, w, lay, learn_ff=False)
        p0 = next(p for p, o in lay.items() if o == o_move)
        free = [q for q in range(L) if q != p0 and all(rd(q, p) >= 4 for p, o in lay.items() if o != o_move)]
        q = max(free, key=lambda q: rd(q, p0)); del lay[p0]; lay[q] = o_move
        seen, _ = hs.run_episode(t, w, lay, learn_ff=False)
        if o_move in seen:
            res.append(rd(recall(t, o_move), q) <= 2)
    print(f"object {o_move:2d} moved {p0} -> {q}: recalled within 2 on {np.mean(res):.2f} of {len(res)} walks that passed it")
