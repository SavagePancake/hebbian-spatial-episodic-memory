"""
Hebbian spatial / episodic memory simulation.

An agent random-walks a 1D ring track. At every step the network receives:
  - location input : grid-like (multi-scale periodic) features of the current position
  - action input   : one-hot of the action that just moved it here (left / stay / right)
  - object input   : sparse pattern of an object, only when the agent is standing on it

Memory layer: N identical neurons, no pre-assigned populations.
  - feedforward weights W  : slow competitive Hebbian learning (instar rule + k-WTA)
  - adaptive thresholds    : 'band' homeostasis -- revives dead neurons, calms overactive ones, but does NOT
                             force equal usage (strict equal usage prevents object cells from forming)
  - novelty boost          : feedforward plasticity x obj_salience on steps where an object is visible
  - recurrent weights R    : fast Hebbian (outstar) binding of co-active neurons, with a short eligibility
                             trace; rewritten every episode
  - readouts U (location), V (action): slow Hebbian outstar with passive decay, teacher = actual location /
                             action. Slow on purpose: they can only learn structure that is stable across episodes.

Query: present ONLY the object pattern, let the network settle through R, read out location and action.
Nothing in the code assigns a neuron to a population; classes are measured after training.
"""
import numpy as np

DEFAULTS = dict(
    L=60,                       # positions on the ring
    periods=(60, 30, 20, 15, 12, 10),
    n_phases=6,
    M=12,                       # object pool size
    K=6,                        # objects placed per episode
    D_obj=60, obj_active=6,     # object pattern dimension / active units
    min_sep=4,                  # min distance between placed objects
    N=400, k=20,                # memory neurons, winners per step
    g_loc=1.0, g_act=0.5, g_obj=1.0,
    eta_ff=0.02,                # slow feedforward learning
    obj_salience=5.0,           # novelty boost: multiplier on eta_ff on steps where an object is visible
    eta_theta=0.001, theta_clip=0.5,
    homeo="band",               # 'equal': push every neuron to k/N usage | 'band': only revive dead / calm overactive
    r_min=0.005, r_max=0.15, rate_tau=2000.0,
    eta_R=0.5,                  # fast recurrent (episodic) learning
    eta_U=0.002, eta_V=0.002,   # readout learning (slow: can only learn structure stable across episodes)
    T=300, E=400,               # steps per episode, episodes
    p_repeat=0.8,               # action persistence of the random walk
    layout="shuffled",          # 'shuffled' | 'fixed' | 'none'
    n_iter=10, beta=2.0, gamma=1.0,  # recall dynamics
    cue_steps=10,               # recall iterations with the cue on (then cue removed); 10 = held for the whole query
    rho=0.0,                    # peak-proportional feedback inhibition (0 = plain k-WTA)
    readout="outstar",          # 'outstar' (Hebbian) | 'delta' (error-driven)
    decay_U=1e-4,               # passive decay of readout synapses per step
    r_gate="binary",            # recurrent learning gated by 'binary' activity or 'graded' rate
    input_norm="group",         # 'total': divide whole input by its norm | 'group': each stream already unit norm, no joint norm
    lam_trace=0.6,              # eligibility trace for recurrent learning (0 = coincident activity only)
    seed=0,
)


def ring_dist(a, b, L):
    d = np.abs(a - b) % L
    return np.minimum(d, L - d)


RHO = [0.0]


def kwta(h, k, rho=None):
    """k-winners-take-all with graded output in [0,1].
    rho > 0 adds feedback inhibition proportional to the peak drive: a neuron must also exceed rho * max(h),
    so weakly driven neurons are not forced on just to fill k slots."""
    rho = RHO[0] if rho is None else rho
    idx = np.argpartition(h, -(k + 1))
    top = idx[-k:]
    thr = h[idx[-(k + 1)]]
    hm = h[top].max()
    if rho > 0 and hm > 0:
        thr2 = max(thr, rho * hm)
        keep = top[h[top] > thr2]
        if len(keep):
            top, thr = keep, thr2
    y = np.zeros_like(h)
    v = h[top] - thr
    m = v.max()
    if m > 0:
        y[top] = v / m
    else:
        y[top] = 1.0
    return y


class World:
    def __init__(self, c, rng):
        self.c, self.rng = c, rng
        L = c["L"]
        pos = np.arange(L)
        feats = []
        for lam in c["periods"]:
            for j in range(c["n_phases"]):
                phi = 2 * np.pi * j / c["n_phases"]
                feats.append(np.maximum(0, np.cos(2 * np.pi * pos / lam + phi)) ** 2)
        F = np.array(feats).T
        self.F = F / np.linalg.norm(F, axis=1, keepdims=True)          # L x D_loc
        O = np.zeros((c["M"], c["D_obj"]))
        for m in range(c["M"]):
            O[m, rng.choice(c["D_obj"], c["obj_active"], replace=False)] = 1
        self.O = O / np.linalg.norm(O, axis=1, keepdims=True)          # M x D_obj
        self.D_loc, self.D_act, self.D_obj = self.F.shape[1], 3, c["D_obj"]
        self.D = self.D_loc + self.D_act + self.D_obj
        self.sl_loc = slice(0, self.D_loc)
        self.sl_act = slice(self.D_loc, self.D_loc + 3)
        self.sl_obj = slice(self.D_loc + 3, self.D)
        self.fixed_layout = self._sample_layout()

    def _sample_layout(self):
        c, rng = self.c, self.rng
        objs = rng.choice(c["M"], c["K"], replace=False)
        while True:
            locs = rng.choice(c["L"], c["K"], replace=False)
            if c["K"] < 2:
                break
            d = ring_dist(locs[:, None], locs[None, :], c["L"])
            np.fill_diagonal(d, c["L"])
            if d.min() >= c["min_sep"]:
                break
        return dict(zip(locs.tolist(), objs.tolist()))   # location -> object id

    def new_layout(self):
        if self.c["layout"] == "none":
            return {}
        if self.c["layout"] == "fixed":
            return dict(self.fixed_layout)
        return self._sample_layout()

    def x(self, pos, act, obj):
        c = self.c
        x = np.zeros(self.D)
        if pos is not None:
            x[self.sl_loc] = c["g_loc"] * self.F[pos]
        if act is not None:
            x[self.sl_act][act] = c["g_act"]
        if obj is not None:
            x[self.sl_obj] = c["g_obj"] * self.O[obj]
        if c["input_norm"] == "group":
            return x
        n = np.linalg.norm(x)
        return x / n if n > 0 else x

    def walk(self, T):
        """Action-driven random walk. Returns positions, arrival actions."""
        c, rng, L = self.c, self.rng, self.c["L"]
        pos = np.empty(T, int)
        acts = np.empty(T, int)
        p = rng.integers(L)
        a = rng.integers(3)
        for t in range(T):
            if rng.random() > c["p_repeat"]:
                a = rng.integers(3)
            p = (p + (a - 1)) % L          # action 0=left, 1=stay, 2=right
            pos[t], acts[t] = p, a
        return pos, acts


class Net:
    def __init__(self, c, world, rng):
        self.c, self.w = c, world
        N, D, L = c["N"], world.D, c["L"]
        W = rng.random((N, D))
        self.W = W / np.linalg.norm(W, axis=1, keepdims=True)
        self.theta = np.zeros(N)
        self.rate = np.full(N, c["k"] / N)
        self.R = np.zeros((N, N))
        self.U = np.zeros((L, N))
        self.V = np.zeros((3, N))
        self.ytr = np.zeros(N)

    def ff(self, x):
        return kwta(self.W @ x - self.theta, self.c["k"])

    def learn_step(self, x, y, pos, act, obj_visible, learn_ff=True):
        c = self.c
        on = np.flatnonzero(y)
        if learn_ff:
            eta = c["eta_ff"] * (c["obj_salience"] if obj_visible else 1.0)
            Wa = self.W[on] + eta * y[on, None] * (x[None, :] - self.W[on])
            self.W[on] = Wa / np.linalg.norm(Wa, axis=1, keepdims=True)
            if c["homeo"] == "equal":
                self.theta += c["eta_theta"] * ((y > 0) - c["k"] / c["N"])
            else:
                self.rate += ((y > 0) - self.rate) / c["rate_tau"]
                self.theta += c["eta_theta"] * (np.maximum(self.rate - c["r_max"], 0)
                                                - np.maximum(c["r_min"] - self.rate, 0)) * c["N"] / c["k"]
            np.clip(self.theta, -c["theta_clip"], c["theta_clip"], out=self.theta)
            # readouts (local delta rule, teacher = actual location / action)
            tL = np.zeros(c["L"]); tL[pos] = 1
            tA = np.zeros(3); tA[act] = 1
            if c["decay_U"] > 0:
                self.U *= (1 - c["decay_U"]); self.V *= (1 - c["decay_U"])
            if c["readout"] == "delta":
                self.U[:, on] += c["eta_U"] * (tL - self.U @ y)[:, None] * y[None, on]
                self.V[:, on] += c["eta_V"] * (tA - self.V @ y)[:, None] * y[None, on]
            else:  # Hebbian outstar: column j tracks the location / action distribution when j is active
                self.U[:, on] += c["eta_U"] * (tL[:, None] - self.U[:, on]) * y[None, on]
                self.V[:, on] += c["eta_V"] * (tA[:, None] - self.V[:, on]) * y[None, on]
        # fast recurrent outstar: column j (presyn) tracks the pattern present when j fires.
        # with lam_trace > 0 the stored pattern also includes recently active neurons (eligibility trace)
        self.ytr = np.maximum(y, c["lam_trace"] * self.ytr)
        post = self.ytr
        gate = (y[on] > 0).astype(float) if c["r_gate"] == "binary" else y[on]
        self.R[:, on] += c["eta_R"] * (post[:, None] - self.R[:, on]) * gate[None, :]
        self.R[on, on] = 0.0

    def recall(self, x_cue, beta=None):
        c = self.c
        beta = c["beta"] if beta is None else beta
        d = self.W @ x_cue
        y = kwta(d - self.theta, c["k"])
        for it in range(c["n_iter"]):
            rec = self.R @ y / (y.sum() + 1e-9)
            g = c["gamma"] if it < c["cue_steps"] else 0.0
            y = kwta(g * d + beta * rec - self.theta, c["k"])
        return y

    def decode(self, y):
        return int(np.argmax(self.U @ y)), int(np.argmax(self.V @ y))


def run_episode(net, world, layout, learn_ff=True, record=False):
    c = net.c
    pos, acts = world.walk(c["T"])
    last_seen = {}  # obj -> (t, pos, act)
    rec = dict(y=[], pos=pos, act=acts, obj=np.full(c["T"], -1)) if record else None
    net.ytr[:] = 0
    for t in range(c["T"]):
        p, a = pos[t], acts[t]
        o = layout.get(int(p))
        x = world.x(p, a, o)
        y = net.ff(x)                      # encoding is feedforward-driven
        net.learn_step(x, y, p, a, o is not None, learn_ff=learn_ff)
        if o is not None:
            last_seen[o] = (t, int(p), int(a))
        if record:
            rec["y"].append(y)
            if o is not None:
                rec["obj"][t] = o
    if record:
        rec["y"] = np.array(rec["y"])
    return last_seen, rec


def probe(net, world, last_seen, rng):
    """Query each encountered object; recall with and without fast recurrent weights."""
    c, L = net.c, net.c["L"]
    out = {}
    for mode, beta in (("rec", c["beta"]), ("ffonly", 0.0)):
        errs, act_ok, nav = [], [], []
        for o, (t, p_true, a_true) in last_seen.items():
            y = net.recall(world.x(None, None, o), beta=beta)
            p_hat, a_hat = net.decode(y)
            errs.append(ring_dist(p_hat, p_true, L))
            act_ok.append(a_hat == a_true)
            # navigation: from every start, is the chosen direction (toward recalled loc) correct?
            s = np.arange(L)
            dt = (p_true - s) % L
            dh = (p_hat - s) % L
            valid = (dt != 0) & (dt != L // 2)
            true_dir = np.where(dt < L / 2, 1, -1)
            hat_dir = np.where(dh == 0, 0, np.where(dh < L / 2, 1, np.where(dh == L / 2, 0, -1)))
            nav.append(np.mean(hat_dir[valid] == true_dir[valid]))
        out[mode] = dict(err=float(np.mean(errs)) if errs else np.nan,
                         acc2=float(np.mean(np.array(errs) <= 2)) if errs else np.nan,
                         act=float(np.mean(act_ok)) if act_ok else np.nan,
                         nav=float(np.mean(nav)) if nav else np.nan,
                         n=len(errs))
    return out


def analyze_cells(net, world, rng, n_eps=30):
    """Freeze feedforward learning, collect activity, compute per-neuron tuning metrics."""
    c, L, N = net.c, net.c["L"], net.c["N"]
    Y, P, A, OB = [], [], [], []
    R_snap = None
    lay_snap = None
    for e in range(n_eps):
        lay = world.new_layout()
        _, rec = run_episode(net, world, lay, learn_ff=False, record=True)
        Y.append(rec["y"]); P.append(rec["pos"]); A.append(rec["act"]); OB.append(rec["obj"])
        if e == n_eps - 1:
            R_snap, lay_snap = net.R.copy(), lay
    # split-half stability: correlate rate maps from even vs odd episodes (stable place field -> high)
    def rmap(idx):
        Yh = np.concatenate([Y[i] for i in idx]); Ph = np.concatenate([P[i] for i in idx])
        return np.array([Yh[Ph == x].mean(0) if np.any(Ph == x) else np.zeros(N) for x in range(L)])
    ra, rb = rmap(range(0, n_eps, 2)), rmap(range(1, n_eps, 2))
    za, zb = ra - ra.mean(0), rb - rb.mean(0)
    stab = (za * zb).sum(0) / (np.sqrt((za ** 2).sum(0) * (zb ** 2).sum(0)) + 1e-12)
    Y, P, A, OB = map(np.concatenate, (Y, P, A, OB))
    mean = Y.mean(0)
    stab[mean < 1e-3] = 0
    # spatial information (Skaggs), all steps
    occ = np.bincount(P, minlength=L) / len(P)
    rm = np.array([Y[P == x].mean(0) if np.any(P == x) else np.zeros(N) for x in range(L)])  # L x N
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rm / mean[None, :]
        si = np.nansum(occ[:, None] * ratio * np.log2(np.where(ratio > 0, ratio, 1)), axis=0)
    si[mean < 1e-4] = 0
    # object responsiveness
    has = OB >= 0
    r_obj = Y[has].mean(0) if has.any() else np.zeros(N)
    r_non = Y[~has].mean(0)
    ori = (r_obj - r_non) / (r_obj + r_non + 1e-9)
    # object identity selectivity (fraction of object-evoked activity going to best object)
    if has.any():
        per_obj = np.array([Y[OB == m].mean(0) if np.any(OB == m) else np.zeros(N) for m in range(c["M"])])
        obj_sel = per_obj.max(0) / (per_obj.sum(0) + 1e-9)
        best_obj = per_obj.argmax(0)
    else:
        obj_sel = np.zeros(N); best_obj = np.zeros(N, int)
    # direction selectivity
    rl, rr = Y[A == 0].mean(0), Y[A == 2].mean(0)
    dsi = (rr - rl) / (rr + rl + 1e-9)
    # weight composition
    W = net.W
    f_loc = (W[:, world.sl_loc] ** 2).sum(1)
    f_act = (W[:, world.sl_act] ** 2).sum(1)
    f_obj = (W[:, world.sl_obj] ** 2).sum(1)
    active = mean > 1e-3
    cls = np.full(N, "silent", dtype=object)
    cls[active & (f_obj > 0.5)] = "object"
    cls[active & (f_loc > 0.5)] = "spatial"
    cls[active & (f_obj <= 0.5) & (f_loc <= 0.5)] = "mixed"
    place_center = rm.argmax(0)
    return dict(si=si, stab=stab, ori=ori, obj_sel=obj_sel, best_obj=best_obj, dsi=dsi,
                f_loc=f_loc, f_act=f_act, f_obj=f_obj, mean=mean, active=active, cls=cls,
                ratemap=rm, place_center=place_center, R=R_snap, layout=lay_snap)


def bimodality_coefficient(v):
    from scipy.stats import skew, kurtosis
    n = len(v)
    g, k = skew(v), kurtosis(v)  # excess kurtosis
    return (g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def run(cfg=None, verbose=False, analyze=True):
    c = dict(DEFAULTS)
    if cfg:
        c.update(cfg)
    RHO[0] = c["rho"]
    rng = np.random.default_rng(c["seed"])
    world = World(c, rng)
    net = Net(c, world, rng)
    hist = []
    for e in range(c["E"]):
        lay = world.new_layout()
        last_seen, _ = run_episode(net, world, lay)
        if last_seen:
            pr = probe(net, world, last_seen, rng)
            hist.append(pr)
        if verbose and (e % 50 == 0 or e == c["E"] - 1) and last_seen:
            print(e, {m: {k: round(v, 3) for k, v in d.items()} for m, d in pr.items()})
    res = dict(cfg=c, hist=hist)
    if analyze:
        res["cells"] = analyze_cells(net, world, rng)
    res["net"], res["world"] = net, world
    return res
