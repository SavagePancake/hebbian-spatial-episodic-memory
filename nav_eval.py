"""Held-out evaluation (episodes 300-399, never used by evolution), 10 lifetimes per condition."""
import json, pickle
import numpy as np
from multiprocessing import Pool
import nav, nav_sr

TEST = np.arange(300, 400)
N_EPS = 300           # 300 episodes x 12 trials = 3600 trials per lifetime
SEEDS = list(range(500, 510))
evo_sr = json.load(open("results/evolved_sr.json"))["evolved"]
evo_mf = json.load(open("results/evolved_mf.json"))["evolved"]
MANUAL_SR = dict(eta_M=0.02, gamma_M=0.99, eta_T=0.1, beta=20.0, w_r=1.0, kappa=0.3)

CONDS = {
    "random":            ("mf", {}, "recall", "random"),
    "mf_hand":           ("mf", {}, "recall", "learned"),
    "mf_evolved":        ("mf", evo_mf, "recall", "learned"),
    "mf_evolved_oracle": ("mf", evo_mf, "oracle", "learned"),
    "sr_hand":           ("sr", {}, "recall", None),
    "sr_manual":         ("sr", MANUAL_SR, "recall", None),
    "sr_evolved":        ("sr", evo_sr, "recall", None),
    "sr_evolved_oracle": ("sr", evo_sr, "oracle", None),
    "sr_evolved_nogoal": ("sr", evo_sr, "none", None),
}
_env = None
def job(args):
    global _env
    if _env is None:
        _env = nav.Env()
    name, seed = args
    kind, p, mode, pol = CONDS[name]
    if kind == "mf":
        r = nav.lifetime(_env, p, seed, TEST, N_EPS, goal_mode=mode, policy=pol)
        extra = dict(W=r["W"], k=r["k"], p=r["p"]) if seed == SEEDS[0] else {}
    else:
        r = nav_sr.sr_run(_env, p, seed, TEST, N_EPS, goal_mode=mode)
        extra = dict(M=r["M"].astype(np.float32), T=r["T"].astype(np.float32), p=r["p"]) if seed == SEEDS[0] else {}
    keep = {k: r[k] for k in ["eff", "succ", "dir_ok", "rec_ok", "d0", "starts", "goals", "first"]}
    keep.update(extra)
    return name, seed, keep

if __name__ == "__main__":
    jobs = [(n, s) for n in CONDS for s in SEEDS]
    res = {}
    with Pool(2) as pool:
        for name, seed, keep in pool.imap_unordered(job, jobs):
            res.setdefault(name, {})[seed] = keep
    pickle.dump(dict(res=res, evo_sr=evo_sr, evo_mf=evo_mf, manual=MANUAL_SR), open("results/nav_eval.pkl", "wb"))
    for name in CONDS:
        rs = res[name]; t = 2 * N_EPS * 12 // 3
        f = lambda key: np.mean([rs[s][key][t:].mean() for s in rs])
        print(f"{name:18s} | last third: efficiency {f('eff'):.2f} success {f('succ'):.2f} first move right way {f('dir_ok'):.2f}")
