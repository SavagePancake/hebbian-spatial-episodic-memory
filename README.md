# Hebbian spatial and episodic memory

Can a layer of identical, randomly wired neurons sort itself into **place cells** and **object (episodic) cells** using only local Hebbian learning, without anyone assigning roles the way [Rolls, Stringer & Trappenberg (2002)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1691002/) did?

A simulated agent random-walks a 60-position ring track while objects are reshuffled every episode. A 400-neuron memory layer learns from three inputs (location, last move, object in view) with competitive Hebbian learning, homeostatic thresholds and fast one-shot links between neurons. It is then asked "where was object *o*?" with only the object as input. A second stage uses the memory to walk to a cued object.

**Interactive explorer** (runs the trained network in the browser, with a full equation-level description): https://claude.ai/artifact/YN2ug3WkAfPxHrxuKMUPLe. The same page is in [`explorer/`](explorer/).

## Results

| | |
|---|---|
| Cell types in the seed-0 network | 301 place, 84 object, 6 mixed, 9 silent (3-seed mean: 308 / 78 / 8) |
| Recall within 2 positions, last 100 training episodes, 3 seeds | **65%**; 36% without the fast links; chance 8% |
| Recall with weights frozen (seed 0, 300 new layouts) | 60% |
| Walks that reach a cued object within 32 steps (held out, 10 agents) | **83%** evolved predictive-map navigator · 95% with perfect memory · 56% blind to the goal until one step away · 54% reward-only actor-critic · 33% before evolution · 11% random walk |

Which ingredients matter (3 seeds each; recall over the last 100 episodes):

| Run | Place | Object | Mixed | Recall |
|---|---:|---:|---:|---:|
| Main: objects reshuffled each episode | 308 | 78 | 8 | 65% |
| Objects never move | 344 | 0 | 56 | 98% |
| No objects | 400 | 0 | 0 | – |
| No novelty boost | 399 | 1 | 0 | 33% |
| Strict homeostasis (equal usage) | 352 | 33 | 12 | 40% |
| Object input ×2 | 220 | 180 | 0 | 22% |

When objects never move, cells become object-plus-place conjunctions (a lookup table) instead of separate object cells.

![Cells split into place and object populations](figures/fig1_split.png)
![Navigation learning](figures/nav_fig1_learning.png)

## Model

**Input** (99 numbers): `x = [F(p); 0.5·e_a; O(o)]`
- `F(p)` is a 36-number grid-like fingerprint: `max(0, cos(2πp/λ + 2πj/6))²` for λ ∈ {60, 30, 20, 15, 12, 10} and j = 0..5, scaled to unit length.
- `e_a` is the one-hot last move (Left/Stay/Right).
- `O(o)` is the object code: 6 of 60 lines on, unit length, or 0 if no object is in view.

**Each step** (400 neurons, k = 20):

| | Rule | Settings |
|---|---|---|
| Drive | `h = W x − θ` | W random uniform, rows unit length; θ = 0 |
| Competition | top 20 fire, `y_i = (h_i − τ) / max(h − τ)`, τ = 21st-largest h | |
| Slow Hebbian (instar) | `w_i ← normalise(w_i + η y_i (x − w_i))` for winners | η = 0.02; 0.1 when an object is in view |
| Homeostasis | `r_i ← r_i + ([y_i>0] − r_i)/2000`; `θ_i ← clip(θ_i + 0.02([r_i − 0.15]₊ − [0.005 − r_i]₊), ±0.5)` | band 0.5–15% |
| Fast links | `e ← max(y, 0.6e)`; for winners j: `R[:,j] ← R[:,j] + 0.5(e − R[:,j])`, `R[j,j] = 0` | e reset each episode |
| Decoders (read-out only) | `U[:,j] ← U[:,j] + 0.002 y_j (onehot(p) − U[:,j])`, all of U decays ×(1 − 1e-4) | same for move (V) |

**Recall:** with `d = W[0; 0; O(o)]`, set `y⁰ = kWTA(d − θ)`, then for n = 1..10 `yⁿ = kWTA(d + 2·R yⁿ⁻¹ / Σyⁿ⁻¹ − θ)`. The answer is `argmax U y¹⁰`.

**World:**
- 6 of 12 objects are placed at least 4 apart, reshuffled every episode.
- The walk repeats its last move with probability 0.8.
- Training is 400 episodes × 300 steps.

**Cell labels:** after 30 frozen episodes, a neuron is an object cell if ‖w_obj‖² > 0.5, a place cell if ‖w_loc‖² > 0.5, mixed otherwise, and silent if its mean firing is below 1e-3.

**Navigation** (`nav_sr.py`). The codes are `s(p) = kWTA(W[F(p);0;0] − θ)` for "here" and the recall pattern `g` for the goal. While wandering, with no reward, it learns:
- a predictive map `M ← M + η_M (s_t + γ M s_{t+1} − M s_t) s_tᵀ`, starting from the identity;
- per-move action maps `T_a ← T_a + η_T (s_{t+1} − T_a s_t) s_tᵀ`.

Each step chooses by softmax over `Q_a = w_r (ŝ_a·g)/‖g‖² + (ŝ_a·Mᵀg)/|g·Mᵀg| + κ[repeat move]`, where `ŝ_a = T_a s(here)` and Q is rescaled to its range with inverse temperature β.

A (μ/μ_w, λ) evolution strategy (16 candidates, best 4, 20 generations) tuned (η_M, γ, η_T, β, w_r, κ) on training episodes 0–299 of a 400-episode recall pool. Episodes 300–399 are held out. The evolved values were η_M 0.019, γ 0.987, η_T 0.0051, β 14.2, w_r 0.25, κ 0.87.

## Reproduce

```bash
pip install -r requirements.txt      # tested with Python 3.13, numpy 2.5, numba 0.68

python run_experiments.py            # 6 conditions x 3 seeds -> results/results.pkl
python plots.py                      # -> figures/fig1-3
python export_model.py               # seed-0 model -> explorer/model.json (~30 s)
python train_replay.py               # training snapshots -> explorer/replay.json
python frozen_recall.py              # frozen-weight recall and the moved-object test

python -c "import nav; nav.build_pool()"   # recall pool for navigation -> results/nav_pool.npz
python evolve.py sr                  # predictive-map navigator -> results/evolved_sr.json
python evolve.py mf                  # reward-only actor-critic baseline -> results/evolved_mf.json
python nav_eval.py                   # held-out evaluation -> results/nav_eval.pkl
python nav_plots.py                  # -> figures/nav_fig1-3
```

Runs are deterministic given the seed. `export_model.py` and `train_replay.py` reproduce the committed `explorer/*.json` byte for byte.

To open the explorer locally, start a server (it fetches JSON files) and go to http://localhost:8000:

```bash
cd explorer && python -m http.server 8000
```

## Files

| File | What it is |
|---|---|
| `hebb_sim.py` | World (track, fingerprints, objects, walk), memory network, recall, cell analysis |
| `run_experiments.py`, `plots.py` | Main and control conditions; figures 1–3 |
| `export_model.py`, `train_replay.py` | Data for the browser explorer |
| `frozen_recall.py` | Recall with frozen feedforward weights |
| `nav.py` | Navigation recall pool; reward-only actor-critic baseline |
| `nav_sr.py` | Predictive-map + action-map navigator |
| `evolve.py`, `nav_eval.py`, `nav_plots.py` | Evolution strategy, held-out evaluation, navigation figures |
| `pi.py`, `pi_exp.py`, `pi_plots.py` | Optional extension, set aside: path integration (position tracked from moves via the learned action map, with landmark corrections). Not used by the explorer. |
| `results/` | Saved results, recall pool, evolved settings and evolution logs |
| `figures/` | All figures |
| `explorer/` | Interactive page (`index.html`) and its exported model and training replay |

Large regenerable files (`results/nav_eval.pkl`, `results/pi_*.pkl`, `results/seed0_net.pkl`) are not committed.

## Limitations

- One rate-based layer stands in for entorhinal cortex, dentate gyrus, CA3 and CA1, on a 1-D ring.
- The location fingerprint is given at every step rather than path-integrated.
- Real hippocampal cells mostly mix place and object information (rate remapping). Fully separate object cells are less typical.
- Recall fails for about a third of objects. Some objects fail consistently, because a few place cells keep part of that object in their weights from training.

## Related work

- Rolls, Stringer & Trappenberg (2002), *Proc. R. Soc. B*: unified spatial and episodic memory model with hand-assigned populations.
- Whittington et al. (2020), *Cell*: Tolman-Eichenbaum Machine; learns grid, place and object-vector cells by gradient descent.
- Chandra, Sharma, Chaudhuri & Fiete (2025), *Nature*: Vector-HaSH; episodic memory on a fixed grid-cell scaffold.
- Foster, Morris & Dayan (2000), *Hippocampus*: actor-critic place-cell navigation fails when the goal moves.
