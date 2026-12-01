"""Evolution strategy over learning-rule parameters. Fitness = mean navigation efficiency over a lifetime
(rewards learning fast and learning well), on TRAINING episodes only. Usage: python3 evolve.py sr|mf"""
import sys, json, time
import numpy as np
from multiprocessing import Pool
import nav, nav_sr

KIND = sys.argv[1]
TRAIN = np.arange(0, 300)

if KIND == "sr":
    # name: (low, high, scale)   'log' = search log10, 'g' = search log10(1 - gamma)
    SPEC = {"eta_M": (1e-3, 0.2, "log"), "gamma_M": (0.8, 0.999, "g"), "eta_T": (5e-3, 1.0, "log"),
            "beta": (0.5, 100.0, "log"), "w_r": (0.01, 10.0, "log"), "kappa": (0.0, 1.0, "lin")}
    START = dict(nav_sr.SR_DEFAULT)
    LAM, MU, GENS, SEEDS, N_EPS = 16, 4, 20, 2, 60
else:
    SPEC = {"eta_actor": (1e-3, 1.0, "log"), "eta_critic": (1e-3, 1.0, "log"), "lambda": (0.0, 0.99, "lin"),
            "gamma": (0.8, 0.999, "g"), "beta": (0.5, 50.0, "log"), "alpha": (0.0, 1.0, "lin"),
            "k_frac": (0.005, 0.2, "log"), "goal_gain": (0.1, 10.0, "log")}
    START = dict(nav.DEFAULT)
    LAM, MU, GENS, SEEDS, N_EPS = 12, 3, 15, 1, 300
NAMES = list(SPEC)


def to_x(p):
    x = []
    for n in NAMES:
        lo, hi, sc = SPEC[n]; v = p[n]
        if sc == "log": x.append((np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)))
        elif sc == "g": x.append((np.log10(1 - v) - np.log10(1 - lo)) / (np.log10(1 - hi) - np.log10(1 - lo)))
        else: x.append((v - lo) / (hi - lo))
    return np.clip(np.array(x), 0, 1)


def to_p(x):
    p = {}
    for n, xi in zip(NAMES, np.clip(x, 0, 1)):
        lo, hi, sc = SPEC[n]
        if sc == "log": p[n] = 10 ** (np.log10(lo) + xi * (np.log10(hi) - np.log10(lo)))
        elif sc == "g": p[n] = 1 - 10 ** (np.log10(1 - lo) + xi * (np.log10(1 - hi) - np.log10(1 - lo)))
        else: p[n] = lo + xi * (hi - lo)
    return p


_env = None
def fitness(args):
    global _env
    if _env is None:
        _env = nav.Env()
    x, seeds = args
    p = to_p(x); vals = []; dirs = []
    for s in seeds:
        try:
            r = nav_sr.sr_run(_env, p, s, TRAIN, N_EPS) if KIND == "sr" else nav.lifetime(_env, p, s, TRAIN, N_EPS)
            vals.append(r["eff"].mean()); dirs.append(r["dir_ok"][len(r["dir_ok"]) // 2:].mean())
        except (ZeroDivisionError, FloatingPointError, ValueError):   # learning blew up (weights diverged): worst fitness
            vals.append(0.0); dirs.append(0.0)
    return float(np.mean(vals)), float(np.mean(dirs))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    mean = to_x(START); sigma = 0.2
    w = np.log(MU + 0.5) - np.log(np.arange(1, MU + 1)); w /= w.sum()
    log = []
    best = (-1, None, None)
    t0 = time.time()
    with Pool(2) as pool:
        start_fit = pool.map(fitness, [(mean, [10_000 + s for s in range(SEEDS)])])[0]
        log.append(dict(gen=-1, best=start_fit[0], mean=start_fit[0], dir=start_fit[1], params=to_p(mean), sigma=sigma))
        print(f"start (hand-set) fitness {start_fit[0]:.3f} dir {start_fit[1]:.2f}", flush=True)
        for g in range(GENS):
            seeds = [1000 * g + s for s in range(SEEDS)]          # common random numbers within a generation
            X = np.clip(mean + sigma * rng.standard_normal((LAM, len(NAMES))), 0, 1)
            X[0] = mean                                           # always re-test the current mean
            res = pool.map(fitness, [(x, seeds) for x in X])
            f = np.array([r[0] for r in res]); d = np.array([r[1] for r in res])
            order = np.argsort(-f)
            if f[order[0]] > best[0]:
                best = (f[order[0]], X[order[0]].copy(), d[order[0]])
            mean = (w[:, None] * X[order[:MU]]).sum(0)
            sigma *= 0.93
            log.append(dict(gen=g, best=float(f[order[0]]), mean=float(f.mean()), dir=float(d[order[0]]),
                            params=to_p(X[order[0]]), mean_params=to_p(mean), sigma=sigma))
            print(f"gen {g:2d} | best {f[order[0]]:.3f} (dir {d[order[0]]:.2f}) | pop mean {f.mean():.3f} | {time.time() - t0:.0f}s | "
                  + ", ".join(f"{k}={v:.3g}" for k, v in to_p(X[order[0]]).items()), flush=True)
        # final pick: re-evaluate final mean and best-ever on fresh validation seeds (still training episodes)
        val_seeds = [777, 778, 779, 780]
        cands = {"final_mean": mean, "best_ever": best[1]}
        vals = {k: pool.map(fitness, [(x, val_seeds)])[0] for k, x in cands.items()}
    pick = max(vals, key=lambda k: vals[k][0])
    out = dict(kind=KIND, start=START, evolved=to_p(cands[pick]), picked=pick, validation={k: v for k, v in vals.items()}, log=log)
    json.dump(out, open(f"results/evolved_{KIND}.json", "w"), indent=1, default=float)
    print("picked", pick, vals[pick], out["evolved"], flush=True)
