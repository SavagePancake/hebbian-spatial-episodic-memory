"""
Model-based navigation with Hebbian learning: a predictive map (successor representation) plus an action model.

State code    : y(p) = memory-layer activity for location p (place cells of the trained model; 400 neurons)
Predictive map: M (400 x 400). M @ y(s) predicts the discounted future place activity from s.
                Learned by a prediction-error-gated Hebbian rule (TD):  dM = eta_M * (y_t + gamma*M y_{t+1} - M y_t) y_t^T
Action model  : T_a (3 x 400 x 400). T_a @ y(s) predicts the place activity after taking action a in s.
                Hebbian delta rule gated by the action taken:  dT_a = eta_T * (y_{t+1} - T_a y_t) y_t^T
Goal / reward : the recalled pattern of the cued object (episodic memory) defines where reward is expected.
Choice        : Q(a) = w_r * immediate + future, both from the predicted next place T_a y(s):
                  immediate = its overlap with the goal pattern (is the next step the goal itself?), scaled to 1 at the goal
                  future    = its predicted discounted future overlap with the goal (via M), scaled to 1 at the goal
                softmax over Q rescaled to its range, inverse temperature beta.
Momentum      : kappa is added to the value of repeating the previous move (left/right), as motor persistence.
Reward 1 on reaching the object; trial fails after max_steps. Both maps keep learning from every step taken.
"""
import numpy as np
from numba import njit

SR_PARAMS = ["eta_M", "gamma_M", "eta_T", "beta", "w_r", "kappa"]
SR_DEFAULT = dict(eta_M=0.05, gamma_M=0.9, eta_T=0.1, beta=5.0, w_r=1.0, kappa=0.0)


@njit(cache=True)
def _active(y, out):
    n = 0
    for i in range(y.shape[0]):
        if y[i] > 0:
            out[n] = i; n += 1
    return n


@njit(cache=True)
def _learn(M, T, y0, a0, a1, n0, y1, a_act, eta_M, gamma, eta_T, tmp, tmp2):
    """One transition y0 --a--> y1. a0: active indices of y0 (n0 of them)."""
    N = M.shape[0]
    # predictions
    for i in range(N):
        tmp[i] = 0.0; tmp2[i] = 0.0
    for t in range(n0):
        j = a0[t]; w = y0[j]
        for i in range(N):
            tmp[i] += M[i, j] * w          # M y0
            tmp2[i] += T[a_act, i, j] * w  # T_a y0
    n1 = _active(y1, a1)
    Mnext = np.zeros(N)
    for t in range(n1):
        j = a1[t]; w = y1[j]
        for i in range(N):
            Mnext[i] += M[i, j] * w
    for t in range(n0):
        j = a0[t]; w = y0[j]
        for i in range(N):
            M[i, j] += eta_M * (y0[i] + gamma * Mnext[i] - tmp[i]) * w
            T[a_act, i, j] += eta_T * (y1[i] - tmp2[i]) * w


@njit(cache=True)
def sr_lifetime(Ycur, Yg, gpos, gcorrect, ep_first, ep_count, ep_order, n_trials, max_steps, explore_steps,
                p_repeat, eta_M, gamma, eta_T, beta, learn_trials, seed, use_goal, w_r, kappa):
    np.random.seed(seed)
    L, N = Ycur.shape
    M = np.eye(N); T = np.zeros((3, N, N))
    a0 = np.zeros(N, np.int64); a1 = np.zeros(N, np.int64)
    tmp = np.zeros(N); tmp2 = np.zeros(N); gvec = np.zeros(N)
    n_tot = len(ep_order) * n_trials
    eff = np.zeros(n_tot); succ = np.zeros(n_tot); first = np.zeros(n_tot, np.int64); rec_ok = np.zeros(n_tot)
    d0s = np.zeros(n_tot); starts = np.zeros(n_tot, np.int64); goals = np.zeros(n_tot, np.int64)
    Q = np.zeros(3)
    tr = 0
    for ei in range(len(ep_order)):
        e = ep_order[ei]
        # exploration walk: learn the predictive map and the action model
        p = np.random.randint(L); a = np.random.randint(3)
        for t in range(explore_steps):
            if np.random.random() > p_repeat:
                a = np.random.randint(3)
            q = (p + a - 1 + L) % L
            n0 = _active(Ycur[p], a0)
            _learn(M, T, Ycur[p], a0, a1, n0, Ycur[q], a, eta_M, gamma, eta_T, tmp, tmp2)
            p = q
        # goal-directed trials
        for _ in range(n_trials):
            gi = ep_first[e] + np.random.randint(ep_count[e])
            g = gpos[gi]
            s = np.random.randint(L)
            while s == g:
                s = np.random.randint(L)
            d = abs(s - g) % L
            d0 = min(d, L - d)
            starts[tr] = s; goals[tr] = g; d0s[tr] = d0; rec_ok[tr] = gcorrect[gi]
            steps = 0; done = False; f = -1; prev = -1
            while steps < max_steps and not done:
                # goal vector M^T y_goal (recomputed: the map keeps learning)
                for i in range(N):
                    gvec[i] = 0.0
                if use_goal:
                    for k in range(N):
                        yk = Yg[gi, k]
                        if yk > 0:
                            for i in range(N):
                                gvec[i] += M[k, i] * yk
                gnorm = 0.0; vg = 0.0
                for i in range(N):
                    gnorm += Yg[gi, i] * Yg[gi, i]; vg += gvec[i] * Yg[gi, i]
                gnorm = max(gnorm, 1e-12); vg = max(abs(vg), 1e-12)
                n0 = _active(Ycur[s], a0)
                qmax = -1e30; qmin = 1e30
                for aa in range(3):
                    acc = 0.0; imm = 0.0
                    for t in range(n0):
                        j = a0[t]; w = Ycur[s, j]
                        for i in range(N):
                            pr = T[aa, i, j] * w
                            acc += pr * gvec[i]; imm += pr * Yg[gi, i]
                    acc = w_r * imm / gnorm + acc / vg
                    if aa == prev and aa != 1:
                        acc += kappa
                    Q[aa] = acc
                    qmax = max(qmax, acc); qmin = min(qmin, acc)
                rng_ = qmax - qmin
                z = 0.0
                for aa in range(3):
                    Q[aa] = np.exp(beta * (Q[aa] - qmax) / rng_) if rng_ > 1e-12 else 1.0
                    z += Q[aa]
                u = np.random.random() * z
                ach = 0 if u < Q[0] else (1 if u < Q[0] + Q[1] else 2)
                if f < 0:
                    f = ach
                prev = ach
                q = (s + ach - 1 + L) % L
                if learn_trials:
                    _learn(M, T, Ycur[s], a0, a1, n0, Ycur[q], ach, eta_M, gamma, eta_T, tmp, tmp2)
                s = q; steps += 1
                if s == g:
                    done = True
            eff[tr] = d0 / steps if done else 0.0
            succ[tr] = 1.0 if done else 0.0
            first[tr] = f
            tr += 1
    return eff, succ, first, rec_ok, d0s, starts, goals, M, T


def sr_run(env, params, seed, ep_set, n_eps, goal_mode="recall", n_trials=12, max_steps=32, explore_steps=300, learn_trials=False):
    import nav
    p = dict(SR_DEFAULT); p.update(params)
    rng = np.random.default_rng(seed + 7)
    order = rng.choice(ep_set, size=n_eps, replace=n_eps > len(ep_set))
    Yg = env.Yg if goal_mode == "recall" else env.Ycur[env.gpos]
    eff, succ, first, rec, d0, st, gl, M, T = sr_lifetime(
        np.ascontiguousarray(env.Ycur), np.ascontiguousarray(Yg), env.gpos, env.gcorrect, env.ep_first, env.ep_count,
        np.asarray(order, np.int64), n_trials, max_steps, explore_steps, 0.8,
        p["eta_M"], p["gamma_M"], p["eta_T"], p["beta"], learn_trials, seed, goal_mode != "none", p["w_r"], p["kappa"])
    return dict(eff=eff, succ=succ, first=first, dir_ok=nav.correct_dir(st, gl, first, env.L), rec_ok=rec, d0=d0,
                starts=st, goals=gl, M=M, T=T, p=p)
