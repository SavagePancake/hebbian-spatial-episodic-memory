"""
Goal-directed navigation on top of the Hebbian memory network.

Each episode: the agent explores (memory binds objects to places in the fast recurrent links, exactly as before).
Then it runs trials: start at a random position, get cued with one of the objects it saw, and walk to it.
Reward 1 on arriving at the object; fewer steps = more discounted reward.

Pathway (all neurons; no decoded coordinates are given to the policy):
  current place  : memory-layer activity for the current location input          (400 neurons, from the trained model)
  goal           : memory-layer activity after RECALLING the cued object          (400 neurons, episodic memory)
  mixing layer   : Z units, fixed random weights from both, top-k fire (Kenyon-cell-like conjunctions)
  action units   : left / stay / right, softmax choice
  critic unit    : predicts future reward
Learning (three-factor, "reward-modulated Hebbian"):
  every synapse keeps an eligibility trace  e <- gamma*lambda*e + pre * (post - alpha*expected_post)
  a global dopamine-like signal  delta = r + gamma*V(next) - V(now)  gates the change:  dW = eta * delta * e
"""
import numpy as np
from numba import njit

LEFT, STAY, RIGHT = 0, 1, 2
PARAM_NAMES = ["eta_actor", "eta_critic", "lambda", "gamma", "beta", "alpha", "k_frac", "goal_gain"]
DEFAULT = dict(eta_actor=0.1, eta_critic=0.1, **{"lambda": 0.8}, gamma=0.95, beta=5.0, alpha=1.0, k_frac=0.05, goal_gain=1.0)


def build_pool(n_eps=400, out="results/nav_pool.npz"):
    """Run the trained memory network through exploration episodes; record what it recalls for each seen object."""
    import hebb_sim as hs
    r = hs.run(dict(seed=0))
    net, w, L = r["net"], r["world"], r["cfg"]["L"]
    Ycur = np.array([hs.kwta(net.W @ w.x(p, None, None) - net.theta, net.c["k"]) for p in range(L)])
    rows = dict(ep=[], obj=[], pos=[], dec=[], Yg=[])
    for e in range(n_eps):
        lay = w.new_layout()
        last_seen, _ = hs.run_episode(net, w, lay, learn_ff=False)
        for o, (t, p, a) in last_seen.items():
            y = net.recall(w.x(None, None, o))
            rows["ep"].append(e); rows["obj"].append(o); rows["pos"].append(p)
            rows["dec"].append(net.decode(y)[0]); rows["Yg"].append(y)
    arr = {k: np.array(v) for k, v in rows.items()}
    np.savez_compressed(out, Ycur=Ycur, **arr)
    ok = hs.ring_dist(arr["dec"], arr["pos"], L) <= 2
    print(f"pool: {n_eps} episodes, {len(arr['ep'])} goal recalls, recall within ±2: {ok.mean():.2f}")


@njit(cache=True)
def _ring(a, b, L):
    d = abs(a - b) % L
    return min(d, L - d)


@njit(cache=True)
def run_lifetime(Hc, Hg, gpos, gcorrect, ep_first, ep_count, ep_order, n_trials, max_steps,
                 eta_a, eta_c, lam, gamma, beta, alpha, k, learn, seed, product):
    """Hc: Z x L current-place drive to the mixing layer. Hg: n_goals x Z goal drive (already scaled).
    Returns per-trial records and the final actor weights."""
    np.random.seed(seed)
    Z, L = Hc.shape
    W = np.zeros((3, Z)); v = np.zeros(Z)
    ea = np.zeros((3, Z)); ec = np.zeros(Z)
    n_tot = len(ep_order) * n_trials
    eff = np.zeros(n_tot); succ = np.zeros(n_tot); first_ok = np.zeros(n_tot); rec_ok = np.zeros(n_tot); d0s = np.zeros(n_tot)
    starts = np.zeros(n_tot, np.int64); goals = np.zeros(n_tot, np.int64)
    h = np.zeros(Z); act = np.zeros(Z, np.int64); act2 = np.zeros(Z, np.int64)
    pi = np.zeros(3)
    tr = 0
    for ei in range(len(ep_order)):
        e = ep_order[ei]
        for _ in range(n_trials):
            gi = ep_first[e] + np.random.randint(ep_count[e])
            g = gpos[gi]
            s = np.random.randint(L)
            while s == g:
                s = np.random.randint(L)
            d0 = _ring(s, g, L)
            starts[tr] = s; goals[tr] = g
            ea[:] = 0.0; ec[:] = 0.0
            # mixing layer for the current state
            for j in range(Z):
                h[j] = max(Hc[j, s], 0.0) * max(Hg[gi, j], 0.0) if product else Hc[j, s] + Hg[gi, j]
            thr = np.partition(h, Z - k)[Z - k]
            na = 0
            for j in range(Z):
                if h[j] >= thr and na < k:
                    act[na] = j; na += 1
            Vs = 0.0
            for t in range(na):
                Vs += v[act[t]]
            Vs /= na
            steps = 0; done = False; first = -1
            while steps < max_steps and not done:
                # policy
                mx = -1e30
                for a in range(3):
                    sacc = 0.0
                    for t in range(na):
                        sacc += W[a, act[t]]
                    pi[a] = beta * sacc / na
                    if pi[a] > mx:
                        mx = pi[a]
                z = 0.0
                for a in range(3):
                    pi[a] = np.exp(pi[a] - mx); z += pi[a]
                for a in range(3):
                    pi[a] /= z
                u = np.random.random()
                a_ch = 0 if u < pi[0] else (1 if u < pi[0] + pi[1] else 2)
                if first < 0:
                    first = a_ch
                # eligibility traces
                ea *= gamma * lam; ec *= gamma * lam
                for t in range(na):
                    j = act[t]
                    ec[j] += 1.0
                    for a in range(3):
                        ea[a, j] += (1.0 if a == a_ch else 0.0) - alpha * pi[a]
                # environment
                s = (s + a_ch - 1 + L) % L
                steps += 1
                r = 0.0
                if s == g:
                    r = 1.0; done = True
                # next state value
                Vn = 0.0; nb = 0
                if not done:
                    for j in range(Z):
                        h[j] = max(Hc[j, s], 0.0) * max(Hg[gi, j], 0.0) if product else Hc[j, s] + Hg[gi, j]
                    thr = np.partition(h, Z - k)[Z - k]
                    for j in range(Z):
                        if h[j] >= thr and nb < k:
                            act2[nb] = j; nb += 1
                    for t in range(nb):
                        Vn += v[act2[t]]
                    Vn /= nb
                delta = r + gamma * Vn - Vs
                if learn:
                    v += eta_c * delta * ec
                    W += eta_a * delta * ea
                if not done:
                    for t in range(nb):
                        act[t] = act2[t]
                    na = nb
                    Vs = Vn
            eff[tr] = d0 / steps if done else 0.0
            succ[tr] = 1.0 if done else 0.0
            d0s[tr] = d0
            rec_ok[tr] = gcorrect[gi]
            first_ok[tr] = first
            tr += 1
    return eff, succ, first_ok, rec_ok, d0s, starts, goals, W


class Env:
    """Holds the precomputed memory pool and builds mixing-layer drives for a given random seed."""
    def __init__(self, path="results/nav_pool.npz", Z=2000, code="fingerprint"):
        d = np.load(path)
        import json
        m = json.load(open("explorer/model.json"))
        self.F = np.array(m["F"]); U = np.array(m["U"]).reshape(m["L"], m["N"])
        self.code = code
        self.Ycur, self.Yg, self.gpos, self.dec, self.ep = d["Ycur"], d["Yg"], d["pos"], d["dec"], d["ep"]
        self.L = self.Ycur.shape[0]; self.Z = Z
        ring = np.abs(self.dec - self.gpos) % self.L
        self.gcorrect = (np.minimum(ring, self.L - ring) <= 2).astype(np.float64)
        eps = np.unique(self.ep)
        self.ep_first = np.array([np.flatnonzero(self.ep == e)[0] for e in eps])
        self.ep_count = np.array([np.sum(self.ep == e) for e in eps])
        self.n_eps = len(eps)
        self.votes = np.maximum(self.Yg @ U.T, 0)                    # location readout of each recalled goal pattern

    def drives_fp(self, seed, goal_mode="recall", goal_gain=1.0):
        """Mixing layer fed by smooth grid-like codes: current = location fingerprint; goal = fingerprint reinstated
        from the memory's location readout (votes over positions projected back onto the fingerprints)."""
        rng = np.random.default_rng(seed)
        D = self.F.shape[1]
        Ac = rng.standard_normal((self.Z, D)); Ag = rng.standard_normal((self.Z, D))
        Hc = np.ascontiguousarray(Ac @ self.F.T)
        if goal_mode == "recall":
            G = self.votes @ self.F
        elif goal_mode == "oracle":
            G = self.F[self.gpos].copy()
        else:
            G = np.zeros((len(self.gpos), D))
        n = np.linalg.norm(G, axis=1, keepdims=True); G = G / np.where(n > 0, n, 1)
        return Hc, np.ascontiguousarray(goal_gain * (G @ Ag.T))

    def drives(self, seed, goal_mode="recall", goal_gain=1.0):
        if self.code == "fingerprint":
            return self.drives_fp(seed, goal_mode, goal_gain)
        rng = np.random.default_rng(seed)
        N = self.Ycur.shape[1]
        Ac = rng.standard_normal((self.Z, N)); Ag = rng.standard_normal((self.Z, N))
        Hc = np.ascontiguousarray(Ac @ self.Ycur.T)                      # Z x L
        if goal_mode == "recall":
            Hg = self.Yg @ Ag.T                                         # n_goals x Z
        elif goal_mode == "oracle":                                     # perfect memory: the place pattern AT the goal
            Hg = self.Ycur[self.gpos] @ Ag.T
        else:                                                           # no goal information
            Hg = np.zeros((len(self.gpos), self.Z))
        return Hc, np.ascontiguousarray(goal_gain * Hg)


def correct_dir(starts, goals, first, L):
    """First move goes the shorter way around (either way counts when the goal is exactly opposite)."""
    fwd = (goals - starts) % L
    ok_right = (fwd <= L // 2) & (first == RIGHT)
    ok_left = (fwd >= L - L // 2) & (first == LEFT)
    return (ok_right | ok_left).astype(float)


def lifetime(env, params, seed, ep_set, n_eps, goal_mode="recall", n_trials=12, max_steps=32, learn=True, policy="learned", product=True):
    p = dict(DEFAULT); p.update(params)
    Hc, Hg = env.drives(seed, goal_mode, p["goal_gain"])
    k = int(max(2, round(p["k_frac"] * env.Z)))
    rng = np.random.default_rng(seed + 7)
    order = rng.choice(ep_set, size=n_eps, replace=n_eps > len(ep_set))
    beta = 0.0 if policy == "random" else p["beta"]
    eff, succ, first, rec, d0, st, gl, W = run_lifetime(Hc, Hg, env.gpos, env.gcorrect, env.ep_first, env.ep_count,
                                               np.asarray(order, np.int64), n_trials, max_steps,
                                               p["eta_actor"], p["eta_critic"], p["lambda"], p["gamma"], beta,
                                               p["alpha"], k, learn and policy != "random", seed, product)
    return dict(eff=eff, succ=succ, first=first, dir_ok=correct_dir(st, gl, first, env.L), rec_ok=rec, d0=d0,
                starts=st, goals=gl, W=W, Hc=Hc, Hg=Hg, k=k, p=p)
