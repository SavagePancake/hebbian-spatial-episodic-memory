import pi, numpy as np, pickle
from multiprocessing import Pool
LM4 = [0, 15, 30, 45]
CONDS = {
    "Lit (sees location every step)":       dict(landmarks="all", slip=0.1),
    "Dark, no slips, no landmarks":         dict(landmarks=[], slip=0.0),
    "Dark, slips, no landmarks":            dict(landmarks=[], slip=0.1),
    "Dark, slips, 1 landmark":              dict(landmarks=[0], slip=0.1),
    "Dark, slips, 2 landmarks":             dict(landmarks=[0, 30], slip=0.1),
    "Dark, slips, 4 landmarks":             dict(landmarks=LM4, slip=0.1),
    "Dark, slips, 8 landmarks":             dict(landmarks=[0, 8, 15, 23, 30, 38, 45, 53], slip=0.1),
    "No path integration, 4 landmarks":     dict(landmarks=LM4, slip=0.1, g_pi=0.0),
}
SEEDS = [201, 202, 203]
b = None
def job(a):
    global b
    if b is None: b = pi.base()
    name, seed = a
    return name, seed, pi.run(CONDS[name], seed, b, n_eps=60)
if __name__ == "__main__":
    res = {}
    with Pool(2) as p:
        for name, seed, r in p.imap_unordered(job, [(n, s) for n in CONDS for s in SEEDS]):
            res.setdefault(name, {})[seed] = r
    pickle.dump(dict(res=res, conds=CONDS), open("results/pi_results.pkl", "wb"))
    for n in CONDS:
        rs = list(res[n].values())
        f = lambda k, fn=np.mean: np.mean([fn(r[k]) for r in rs])
        print(f"{n:36s} | position error {f('err'):.2f}, within ±2 {np.mean([np.mean(r['err'] <= 2) for r in rs]):.2f} | recall ±2 {f('rec_ok'):.2f} | nav efficiency {f('eff'):.2f} success {f('succ'):.2f} first move right {f('first'):.2f}")
