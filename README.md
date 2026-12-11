# Hebbian place cells and object cells

Can a layer of identical neurons sort itself into **place cells** and **object cells** using only local Hebbian learning?

[Rolls, Stringer & Trappenberg (2002)](https://doi.org/10.1098/rspb.2002.2009) showed that one network can store both a map of space and memories of objects, but they decided in advance which neurons were spatial and which were for objects. Here, all 400 memory neurons start out the same. An agent walks around a ring track where objects are moved to new spots every episode. After training, most neurons have become either place cells or object cells. Fast one-shot links between them then let the network answer "where is object 9?" from the object alone.

## Quick start

```bash
pip install -r requirements.txt

python run_experiment.py   # train 6 networks, label their neurons, report recall   (~1-3 min)
python check_recall.py     # extra recall tests on brand-new episodes              (~30 s)
python make_figures.py     # draw the figures in figures/
```

To watch a single network learn, run `python train.py`.

Every run is seeded, so you should get exactly the numbers below.

## Results

**The neurons split into place cells and object cells.** Counts out of 400 memory neurons:

| Objects... | Seed | Place | Object | Mixed | Silent | Recall | Recall without fast links |
|---|---|---:|---:|---:|---:|---:|---:|
| move every episode | 0 | 290 | 87 | 7 | 16 | 69% | 39% |
| | 1 | 292 | 83 | 10 | 15 | 61% | 36% |
| | 2 | 293 | 66 | 29 | 12 | 63% | 34% |
| | **mean** | **291.7** | **78.7** | **15.3** | **14.3** | **64%** | **36%** |
| never move (control) | mean of 3 | 292.3 | 0 | 107.0 | 0.7 | 99% | 100% |

Recall is the share of "where is it?" questions answered within 2 positions, over the last 100 of 400 training episodes. A random guess gets 8%.

The labels come from each neuron's weights, so they are checked against how the neurons fire. With moving objects, a typical place cell's firing map is the same in odd and even test episodes (median correlation 1.00), and a typical object cell sends 100% of its object-driven firing to one object.

![Cell types](figures/cell_types.png)

When objects move, each object turns up at a different spot every episode, so neurons that respond to it lose any link to a place and become pure object cells. When objects never move, an object always arrives together with the same spot, so neurons learn the two as one thing (mixed cells). They then don't need the fast links at all.

![Two example neurons](figures/example_cells.png)

*Drive = a neuron's slow weights times each position's (left) or each object's (right) input pattern. Neuron 264 responds to position 30 and ignores objects. Neuron 384 responds to object 5; its weaker bumps near positions 22 and 51 are left over from the last two episodes, when object 5 sat at positions 22 and 50. Seed 0, end of training.*

**The fast links do most of the recalling.**

![Recall over training](figures/recall_over_training.png)

*Mean of 3 seeds (thick) and each seed (thin).*

`check_recall.py` tests the trained networks on 100 brand-new episodes per seed (about 1,540 questions in all) and answers every question three ways:

![Recall check](figures/recall_check.png)

*Bars: mean over 300 episodes; dots: each seed.*

- **With the links**, recall is 31 points higher than without (95% CI 28-33). The links did better in 245 of 300 episodes, the same in 50 and worse in 5.
- **The 37% without links is not zero memory.** The slow weights and the decoder keep learning a little during the episode. Freeze them and recall without links falls to chance (8%), while the links alone still get 49%.
- **The links have to be from this episode.** Swapping in the links from before the episode gives 17%, worse than no links at all, because old links point to where the object used to be.
- **Memory fades.** With the links, recall is 77% for objects seen in the last 50 steps, 65% for 51-150 steps ago and 54% for 151-299 steps ago.

## How the model works

### The world (`world.py`)

- A ring of **60 positions** (59 is next to 0). Each episode the agent takes a 300-step random walk: each step it moves left, stays or moves right, and keeps its last move 80% of the time.
- **6 of 12 objects** are placed on the track each episode, at least 4 positions apart, at new random spots every episode.
- At every step the network gets **96 inputs**, `x = [F(p); O(o)]`:
  - `F(p)`: 36 numbers describing the position, like grid cells: `max(0, cos(2πp/λ + 2πj/6))²` for wavelengths λ = 60, 30, 20, 15, 12, 10 and 6 phases j each. Nearby positions get similar patterns.
  - `O(o)`: 60 numbers for the object standing here: 6 random lines on, the rest off. All zeros if no object is here.
  - Each half is scaled to length 1, so neither can win just by being bigger.

### One time step (`network.py`)

The memory layer has 400 neurons and three sets of connections, all learned with local Hebbian rules:

| | Connects | Learns |
|---|---|---|
| **W** slow weights | 96 inputs → 400 memory neurons | a little at every step |
| **R** fast links | memory neuron → memory neuron | in one shot; never reset |
| **U** decoder | 400 memory neurons → 60 positions | slowly; only used to read out answers |

Each step:

1. **Drive.** Each neuron adds up input × weight, minus its threshold: `h = W x − θ`.
2. **Compete.** Only the top 20 fire. The cut-off `τ` is the 21st-highest drive, and each winner fires at `y = (h − τ) / (max h − τ)`, so the strongest fires at 1.
3. **Learn.**
   - **Slow weights.** Each winner moves its weights toward the input and rescales them to length 1: `w ← normalize(w + η·y·(x − w))`, with `η = 0.02` (×5 when an object is in view). Over many wins, a neuron's weights become the average of the inputs it won on.
   - **Thresholds.** A neuron that fires more than 15% of the time gets a higher threshold, and one that fires less than 0.5% gets a lower one. In between, nothing changes. Thresholds stay within ±0.5.
   - **Decoder.** Each winner's column of `U` moves toward the current position: `U[:, j] ← U[:, j] + 0.002·y_j·(e_p − U[:, j])`. All of `U` fades by 0.01% per step.
   - **Fast links.** A trace keeps who fired recently: `z ← max(y, 0.6·z)`, reset at the start of each episode. Each winner `j` rewrites its outgoing links halfway toward it: `R[:, j] ← R[:, j] + 0.5·(z − R[:, j])`, with no link from a neuron to itself.

### Why the neurons split

A neuron's weights end up as the average of the inputs it wins on, so what survives is whatever stays the same across those wins.

- A neuron that keeps winning at position 30 always sees the same location pattern `F(30)`. The object part is usually zero, or a different object each time, so it averages away. The result is a **place cell**.
- A neuron that keeps winning when object 5 is in view always sees `O(5)`, but at a different spot every episode, so the location part blurs out. The result is an **object cell**.

### Recall: "where is object 9?" (`network.recall`)

1. **Cue.** Give only the object: `x = [0; O(9)]`. Its drive `d = W x` makes the object cells for object 9 fire (top 20).
2. **Follow the links.** For 10 rounds, neurons fire from the cue plus the fast links of whoever fired last round: `y ← top20(d + 2·R y / Σy − θ)`. The links pull in the place cells that were firing when object 9 was seen.
3. **Decode.** Add up the firing neurons' votes, `U y`, and answer with the position that has the most.

"Without fast links" stops after step 1.

### How neurons are labelled (`cells.py`)

After training, 30 test episodes are run with the slow weights frozen. Then:

- `f_obj` = the share of a neuron's weight on the object inputs (sum of squared object weights; each row of `W` has length 1, so the location share is `1 − f_obj`).
- **Silent** if its average firing is below 0.001.
- **Place** if `f_obj < 0.45`, **object** if `f_obj > 0.55`, **mixed** in between.

Two checks that the labels match how the neurons fire are also computed: place-field stability (correlation of a neuron's firing map in odd vs even test episodes) and object selectivity (share of its object-driven firing that goes to its favourite object).

## Files

| File | What's in it |
|---|---|
| `config.py` | every setting, with a comment on each |
| `world.py` | the track, the location and object codes, the random walk |
| `network.py` | the memory network: one time step, the learning rules, recall |
| `train.py` | running episodes, asking "where is it?", training one network |
| `cells.py` | labelling neurons as place / object / mixed / silent |
| `run_experiment.py` | the main experiment: moving vs fixed objects, 3 seeds each |
| `check_recall.py` | recall tests on new episodes: with, without and with old links; slow learning on or frozen |
| `make_figures.py` | the figures in `figures/` |
| `results/` | `summary.json` and `recall_check.json` (the numbers above); `.pkl` files of the trained networks are written here too but not committed |

## Trying variations

Every setting lives in `config.py`. To try one, make a copy with the change:

```python
from config import Config
from train import train
from cells import measure_cells, count

net, world, history = train(Config(object_boost=1.0))      # no extra learning when an object is in view
print(count(measure_cells(net, world)["labels"]))
```

Other things to try: `objects_move=False`, `n_winners=10`, `lr_fast=0.1`, `n_objects_per_episode=3`.

## Limits

- Location is handed to the network as an input (`F(p)`). It doesn't work out where it is from its own movement.
- The world is a 1D ring with 60 positions and 6 objects per episode.
- Real hippocampal neurons often respond to both places and objects; these mostly pick one.
- About a third of recall questions are still answered wrong.

## Reference

Rolls, E. T., Stringer, S. M. & Trappenberg, T. P. (2002). A unified model of spatial and episodic memory. *Proceedings of the Royal Society B*, 269, 1087–1093. https://doi.org/10.1098/rspb.2002.2009
