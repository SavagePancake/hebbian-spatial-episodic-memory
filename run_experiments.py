"""Run all conditions x seeds and save results for plotting."""
import pickle, collections
import numpy as np
from multiprocessing import Pool
import hebb_sim as hs

BASE = dict(E=400, homeo="band", obj_salience=5, g_obj=1.0, input_norm="group", lam_trace=0.6,
            cue_steps=10, n_iter=10, beta=2.0, decay_U=1e-4, readout="outstar", r_gate="binary")

CONDITIONS = {
    "main (objects shuffled)": {},
    "fixed object layout": dict(layout="fixed"),
    "no objects": dict(layout="none"),
    "equal-usage homeostasis": dict(homeo="equal"),
    "no novelty boost": dict(obj_salience=1),
    "strong object input": dict(g_obj=2.0),
}
SEEDS = [0, 1, 2]


def rebinding_example(net, world, cells, n_eps=4):
    """Where do one object cell's and one place cell's recurrent outputs point, episode by episode?"""
    cls, bo, pc = cells["cls"], cells["best_obj"], cells["place_center"]
    obj_cells = np.flatnonzero(cls == "object")
    if len(obj_cells) == 0:
        return None
    # pick the object with the most dedicated cells and force it into every layout
    target = collections.Counter(bo[obj_cells]).most_common(1)[0][0]
    jo = obj_cells[bo[obj_cells] == target]
    sp = np.flatnonzero(cls == "spatial")
    js = sp[np.argmax(cells["si"][sp])]
    out = []
    for e in range(n_eps):
        lay = world.new_layout()
        if target not in lay.values():
            k0 = next(iter(lay))
            lay[k0] = target
        hs.run_episode(net, world, lay, learn_ff=False)
        true_loc = [p for p, o in lay.items() if o == target][0]
        po = net.U @ net.R[:, jo].mean(1)
        ps = net.U @ net.R[:, js]
        out.append(dict(true_loc=true_loc, obj_proj=po, place_proj=ps))
    return dict(target=int(target), place_center=int(pc[js]), eps=out)


def job(args):
    name, seed = args
    cfg = dict(BASE); cfg.update(CONDITIONS[name]); cfg["seed"] = seed
    r = hs.run(cfg)
    c = r["cells"]
    h = r["hist"]
    def curve(mode, k):
        return np.array([x[mode][k] for x in h])
    cls = c["cls"]
    groups = {"spatial": cls == "spatial", "object": cls == "object"}
    blocks = {}
    if c["R"] is not None:
        for tn, tm in groups.items():
            for sn, sm in groups.items():
                if tm.any() and sm.any():
                    blocks[f"{sn}->{tn}"] = float(c["R"][np.ix_(tm, sm)].mean())
    act = c["active"]
    out = dict(
        name=name, seed=seed,
        acc_rec=curve("rec", "acc2"), acc_ff=curve("ffonly", "acc2"),
        err_rec=curve("rec", "err"), err_ff=curve("ffonly", "err"),
        nav_rec=curve("rec", "nav"), nav_ff=curve("ffonly", "nav"),
        act_rec=curve("rec", "act"),
        counts=dict(collections.Counter(cls)),
        f_obj=c["f_obj"][act], f_loc=c["f_loc"][act],
        si=c["si"], stab=c["stab"], ori=c["ori"], obj_sel=c["obj_sel"], cls=cls, dsi=c["dsi"], f_act=c["f_act"],
        bimod=float(hs.bimodality_coefficient(c["f_obj"][act])) if act.sum() > 3 else np.nan,
        blocks=blocks,
    )
    if seed == 0:
        out["ratemap"] = c["ratemap"]
        out["best_obj"] = c["best_obj"]
        out["place_center"] = c["place_center"]
        out["rebind"] = rebinding_example(r["net"], r["world"], c)
        # object responses: mean activity of each cell to each object identity (object-only input)
        w = r["world"]
        out["obj_resp"] = np.array([r["net"].W @ w.x(None, None, m) for m in range(r["cfg"]["M"])])
    return out


if __name__ == "__main__":
    jobs = [(n, s) for n in CONDITIONS for s in SEEDS]
    with Pool(2) as p:
        res = p.map(job, jobs)
    with open("results/results.pkl", "wb") as f:
        pickle.dump(dict(results=res, base=BASE, conditions=CONDITIONS), f)
    for r in res:
        tail = slice(-100, None)
        print(f"{r['name']:26s} s{r['seed']} | recall acc {np.nanmean(r['acc_rec'][tail]) if len(r['acc_rec']) else float('nan'):.2f} "
              f"ff-only {np.nanmean(r['acc_ff'][tail]) if len(r['acc_ff']) else float('nan'):.2f} "
              f"nav {np.nanmean(r['nav_rec'][tail]) if len(r['nav_rec']) else float('nan'):.2f} | {r['counts']} | BC {r['bimod']:.2f}")
