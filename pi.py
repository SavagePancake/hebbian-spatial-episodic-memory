"""
Path integration: the network no longer gets its location for free.

World     : the location fingerprint is withheld, except on the first step of each episode ("it opens its eyes")
            and whenever the agent stands on a landmark. Moves can slip: with probability `slip` the real
            displacement is one more or one less than intended, and the agent is not told.
Network   : the same trained memory layer (400 neurons). Its activity each step is
                h = W x  +  g_pi * T[intended move] y_prev  -  theta,      y = k-WTA(h)
            W x carries whatever the senses provide (action, an object being touched, a landmark's fingerprint);
            T[move] y_prev is the learned action map, used as action-gated recurrent input: "if I was here and
            I made this move, these neurons should fire now". That's path integration (dead reckoning).
            When a landmark (or the whole world, if lit) is visible, the path-integration input is switched off
            and the senses alone drive the layer, exactly as during training: vision resets the estimate.
Maps      : predictive map M and action map T learned during development in the light (as before), then frozen.
Episode   : 300-step exploration in the dark (fast links bind objects to whatever place pattern is active),
            then 12 navigation trials continuing from where the agent is; reward on touching the cued object.
"""
import os, copy, pickle
import numpy as np
import hebb_sim as hs
import nav_sr

EVO = dict(eta_M=0.0194, gamma_M=0.9874, eta_T=0.0051, beta=14.2, w_r=0.248, kappa=0.871)


def base(path="results/pi_base.pkl"):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    r = hs.run(dict(seed=0))
    net, w = r["net"], r["world"]
    L, N, k = net.c["L"], net.c["N"], net.c["k"]
    Y = np.array([hs.kwta(net.W @ w.x(p, None, None) - net.theta, k) for p in range(L)])
    M = np.eye(N); T = np.zeros((3, N, N))
    a0 = np.zeros(N, np.int64); a1 = np.zeros(N, np.int64); tmp = np.zeros(N); tmp2 = np.zeros(N)
    rng = np.random.default_rng(0)
    for walk in range(300):                       # development in the light: 300 walks x 300 steps
        p = int(rng.integers(L)); a = int(rng.integers(3))
        for t in range(300):
            if rng.random() > 0.8:
                a = int(rng.integers(3))
            q = (p + a - 1) % L
            n0 = nav_sr._active(Y[p], a0)
            nav_sr._learn(M, T, Y[p], a0, a1, n0, Y[q], a, EVO["eta_M"], EVO["gamma_M"], EVO["eta_T"], tmp, tmp2)
            p = q
    b = dict(net=net, world=w, Y=Y, M=M, T=T)
    pickle.dump(b, open(path, "wb"))
    return b


def step_activity(net, w, y_prev, pos, a, obj, sees_loc, g_pi, g_lm, T):
    """When the agent can see where it is, the senses drive the memory layer exactly as in training (vision resets
    the estimate). Otherwise the action-gated path-integration input carries the place pattern forward."""
    x = w.x(pos if sees_loc else None, a, obj)
    h = net.W @ x - net.theta
    if g_pi > 0 and y_prev is not None and not sees_loc:
        on = np.flatnonzero(y_prev)
        h += g_pi * (T[a][:, on] @ y_prev[on])
    return hs.kwta(h, net.c["k"]), x


def run(cfg, seed, b, n_eps=60, n_trials=12, max_steps=32, explore=300):
    cfg = dict(dict(g_pi=2.0, g_lm=4.0), **cfg)
    """cfg: landmarks (list of positions, or 'all' = lit world), slip, g_pi, g_lm."""
    net = copy.deepcopy(b["net"]); w = copy.deepcopy(b["world"]); M, T = b["M"], b["T"]
    w.rng = np.random.default_rng(seed); rng = np.random.default_rng(seed + 1)
    L = net.c["L"]; U = net.U
    lms = set(range(L)) if cfg["landmarks"] == "all" else set(cfg["landmarks"])
    g_pi, g_lm, slip = cfg.get("g_pi", 1.0), cfg.get("g_lm", 1.0), cfg["slip"]
    p_ = EVO
    out = dict(err=[], since=[], phase=[], eff=[], succ=[], first=[], rec_ok=[], d0=[], tr_true=[], tr_est=[], tr_seen=[])

    def move(pos, a):
        d = a - 1
        if rng.random() < slip:
            d += 1 if rng.random() < 0.5 else -1
        return (pos + d) % L

    def log(y, pos, since, phase, ep=None):
        dec = int(np.argmax(U @ y))
        out["err"].append(hs.ring_dist(dec, pos, L)); out["since"].append(since); out["phase"].append(phase)
        if ep == 0:
            out["tr_true"].append(pos); out["tr_est"].append(dec); out["tr_seen"].append(since == 0)

    for e in range(n_eps):
        lay = w.new_layout()
        pos = int(rng.integers(L)); a = 1
        net.ytr[:] = 0
        y, x = step_activity(net, w, None, pos, 1, lay.get(pos), True, g_pi, g_lm, T)   # opens its eyes once
        since = 0
        seen = {}
        for t in range(explore):
            if rng.random() > 0.8:
                a = int(rng.integers(3))
            pos = move(pos, a)
            o = lay.get(pos); sees = pos in lms
            y, x = step_activity(net, w, y, pos, a, o, sees, g_pi, g_lm, T)
            since = 0 if sees else since + 1
            net.learn_step(x, y, pos, a, o is not None, learn_ff=False)      # fast links bind what's active
            if o is not None:
                seen[o] = pos
            log(y, pos, since, 0, e)
        if not seen:
            continue
        objs = list(seen)
        for _ in range(n_trials):
            cands = [o for o in objs if seen[o] != pos] or objs
            g_obj = cands[int(rng.integers(len(cands)))]; tp = seen[g_obj]
            d0 = hs.ring_dist(pos, tp, L)
            if d0 == 0:
                continue
            yg = net.recall(w.x(None, None, g_obj))
            rec_ok = hs.ring_dist(int(np.argmax(U @ yg)), tp, L) <= 2
            gvec = M.T @ yg; gn = max(yg @ yg, 1e-12); vg = max(abs(gvec @ yg), 1e-12)
            start = pos; prev = -1; steps = 0; first = -1; done = False
            while steps < max_steps and not done:
                on = np.flatnonzero(y)
                Q = np.empty(3)
                for aa in range(3):
                    pr = T[aa][:, on] @ y[on]
                    Q[aa] = p_["w_r"] * (pr @ yg) / gn + (pr @ gvec) / vg + (p_["kappa"] if aa == prev and aa != 1 else 0.0)
                r = Q.max() - Q.min()
                pz = np.exp(p_["beta"] * (Q - Q.max()) / r) if r > 1e-12 else np.ones(3)
                pz /= pz.sum()
                aa = int(rng.choice(3, p=pz))
                if first < 0:
                    first = aa
                pos = move(pos, aa); prev = aa; steps += 1
                o = lay.get(pos); sees = pos in lms
                y, x = step_activity(net, w, y, pos, aa, o, sees, g_pi, g_lm, T)
                since = 0 if sees else since + 1
                log(y, pos, since, 1)
                done = pos == tp
            fwd = (tp - start) % L
            out["eff"].append(d0 / steps if done else 0.0); out["succ"].append(float(done))
            out["first"].append(float((fwd <= L // 2 and first == 2) or (fwd >= L - L // 2 and first == 0)))
            out["rec_ok"].append(float(rec_ok)); out["d0"].append(d0)
    return {k: np.array(v) for k, v in out.items()}
