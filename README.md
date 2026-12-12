# Hebbian spatial and episodic memory

Can a network learn both **where it is** and **where it last saw an object**? In this simulation, 400 memory neurons start with the same learning rules and no assigned roles. As an agent explores a ring, some neurons become selective for places and others for objects. Fast connections between neurons help the agent recall an object's location from its identity alone.

When object locations changed each episode, using fast links at recall raised accuracy from **37% to 68%**. When locations stayed fixed, the trained network recalled nearly every object even when it ignored fast links.

## Paper and figures

[Read the paper](manuscript/Paper.pdf) or [open the LaTeX source](manuscript/Paper.tex). To compile it, run `lualatex Paper.tex` twice from the `manuscript` directory. The source uses the images in `figures/paper/`.

To reproduce the paper figures without changing the saved results, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The plots are saved in `replot/figures/paper/`. To repeat training and evaluation from scratch in a separate folder, run `python reproduce.py --train`. That writes the results and figures to `rerun/`.

## Run the experiment in place

From the repository root, with Python 3 installed, one command rebuilds every result and figure from the same trained networks and prints the numbers the paper quotes:

```bash
python -m pip install -r requirements.txt
python make_everything.py
```

It trains the six networks only if they are missing (or with `--retrain`). Otherwise it reuses them, so every JSON file and figure comes from the same networks. The steps it runs, which also work one at a time:

| Command | What it produces |
|---|---|
| `python run_experiment.py` | Six trained networks (two environments × seeds 0, 1 and 2), saved as local pickle files, plus [the training summary](results/summary.json) |
| `python check_recall.py` | Recall on 100 new episodes per seed: [objects moving](results/recall_check.json) and [objects fixed](results/fixed_recall_check.json) |
| `python export_cells.py` | Weights, input codes and mean activities for Figure 4 in `results/figure4_weights.npz` |
| `python make_figures.py` | Four diagnostic plots in `figures/` covering cell types, example neurons, training and recall |
| `python "paper/Figure 1 (world).py"` … `"paper/Figure 5 (results).py"` | The five paper figures in `figures/paper/` |

For a single training run, use `python train.py`. The default run lasts 400 episodes of 300 steps each.

## Model parameters

[View the parameter table (PNG)](figures/paper/table_parameters.png) for the ring, random walk, learning rules, recall and cell classification. The [table generator](paper/table_parameters.py) reads the defaults from [config.py](config.py) and the classification thresholds from [cells.py](cells.py).

After installing the dependencies, run this from the repository root without training a network.

```bash
python paper/table_parameters.py
```

The script writes `table_parameters.png`, `table_parameters.md` and `table_parameters.tex` to `figures/paper/`. Only the PNG is tracked.

## Paper figures

The [five numbered PNGs](figures/paper/) are ready to view on GitHub. Each has its own script in [paper/](paper/), and `python make_everything.py` redraws all five. Figure 4 reads the saved weight arrays and Figure 5 reads the recall scores in `results/`.

| Figure | What it shows |
|---|---|
| [1. World](figures/paper/Figure%201.png) | The 60-position ring, six objects and the agent's recent path |
| [2. Network](figures/paper/Figure%202.png) | How location and object inputs connect to the memory layer and position decoder |
| [3. Spatial fingerprints](figures/paper/Figure%203.png) | The 36 location inputs and how similar each position is to position 20 |
| [4. Cell specialization](figures/paper/Figure%204.png) | Cell types, preferred positions and object-input weight magnitudes |
| [5. Recall](figures/paper/Figure%205.png) | How object movement, slow learning and fast links affect recall |

## Results

### Which cells emerge?

![Figure 4. Cell types, weight distributions, spatial input drive and object-input weight magnitudes](figures/paper/Figure%204.png)

With moving objects, Figure 4a shows an average of **287 place cells and 80 object cells** per network. In the fixed environment, the same six objects always occupy the same positions. No cells met the object-cell criterion, and about 107 of 400 cells were mixed. The network could learn object and location together.

Panel 4f shows the Euclidean norm of the six weights associated with each object at the end of training. Object codes can share inputs. The extra 30 walks are used only to identify silent cells in this figure.

These counts match `results/summary.json`. Exact values can vary across runs and numerical environments (the same seeds give slightly different networks on different machines).

### Where was the object?

![Figure 5. Recall with fast links used or ignored, across object layouts and learning conditions](figures/paper/Figure%205.png)

After each walk, the network receives an object-only cue for each distinct object encountered. A prediction is correct within two positions of the object, including across the ring boundary. A uniform random guess succeeds **5/60 ≈ 8.3%** of the time.

| Object locations | Learning during exploration | Fast links used at recall | Fast links ignored at recall |
|---|---|---:|---:|
| Change each episode | Slow weights and fast links update | 68% | 37% |
| Change each episode | Only fast links update | 49% | 8% |
| Stay fixed | Slow weights and fast links update | ≈100% | 100% |

Figure 5 reports **100 new episodes per seed** after training. Each seed's score averages episode accuracies. Bars show the mean across three seeds, dots show individual seeds and error bars show ±1 sample standard deviation across seeds. The training summary separately reports recall over the last 100 training episodes.

- **Panel A** compares changing and fixed locations. Both networks continue learning. Their walks are generated separately and can differ even with the same seed.
- **Panel B** reuses the moving-object episodes from panel A. Two copies of each trained network experience identical layouts and walks. One continues all learning. The other freezes the input weights, thresholds and decoder while fast links keep updating.
- **Bar colors** indicate whether recall uses the fast links. Both colors use the trained input weights and decoder. This explains how the fixed-location network can recall objects even when it ignores fast links.

An additional control in `check_recall.py` restores the fast links from just before each episode for the recall test. With slow learning enabled, accuracy falls to 18%, suggesting that older associations can interfere with recall of the current layout.

## How the model works

### The world (`world.py`)

- A ring of **60 positions** (59 is next to 0). Each episode the agent takes a 300-step random walk: each step it moves left, stays or moves right, and has an 80% chance of keeping its last move and otherwise resamples from all three moves.
- **6 of 12 objects** are placed on the track each episode, at least 4 positions apart, with a fresh layout in the moving condition and the same layout throughout the fixed condition.
- At every step the network gets **96 inputs**, `x = [F(p); O(o)]`:
  - `F(p)`: 36 numbers describing the position, like grid cells: `max(0, cos(2πp/λ + 2πj/6))²` for wavelengths λ = 60, 30, 20, 15, 12, 10 and 6 phases j each. Nearby positions get similar patterns.
  - `O(o)`: 60 numbers for the object standing here: 6 random lines on, the rest off. All zeros if no object is here.
  - Each nonzero input block is normalized to length 1.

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

When fast links are ignored, the decoder reads the activity from step 1 directly.

### How neurons are labelled (`cells.py`)

After training, 30 test episodes are run with the slow weights frozen. Then:

- `f_obj` = the share of a neuron's weight on the object inputs (sum of squared object weights; each row of `W` has length 1, so the location share is `1 − f_obj`).
- **Silent** if its average firing is at or below 0.001.
- **Place** if `f_obj < 0.45`, **object** if `f_obj > 0.55`, **mixed** in between.

Two checks that the labels match how the neurons fire are also computed: place-field stability (correlation of a neuron's firing map in odd vs even test episodes) and object selectivity (share of its object-driven firing that goes to its favourite object).

## Source files

| File | What's in it |
|---|---|
| `config.py` | every setting, with a comment on each |
| `world.py` | the track, the location and object codes, the random walk |
| `network.py` | the memory network: one time step, the learning rules, recall |
| `train.py` | running episodes, asking "where is it?", training one network |
| `cells.py` | labelling neurons as place / object / mixed / silent |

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
- The cell labels depend on the chosen activity and weight thresholds.
- Results cover three seeds. Even with both learning mechanisms active, moving-object recall averages about 68%.

## Reference

Rolls, E. T., Stringer, S. M. & Trappenberg, T. P. (2002). A unified model of spatial and episodic memory. *Proceedings of the Royal Society B*, 269, 1087–1093. https://doi.org/10.1098/rspb.2002.2009
