"""
After training: what did each memory neuron become?

1. Run 30 new test episodes with the slow weights frozen and record who fires where.
2. Label each neuron from its slow weights:
       f_obj = share of its weight on the object inputs   (sum of squared object weights;
               each row of W has length 1, so f_loc + f_obj = 1)
       silent  average firing below 0.001
       place   f_obj < 0.45
       object  f_obj > 0.55
       mixed   in between
3. Two checks that the labels match how the neurons fire:
       place-field stability   correlation of a neuron's firing map in odd vs even test episodes
       object selectivity      share of its object-driven firing that goes to its favourite object
"""
import numpy as np

from train import run_episode

PLACE_MAX, OBJECT_MIN, SILENT_BELOW = 0.45, 0.55, 1e-3


def record_activity(net, world, n_episodes=30):
    """Run test episodes (slow weights frozen). Returns firing (steps x neurons), positions, objects (-1 = none)."""
    firing, positions, objects = [], [], []
    for _ in range(n_episodes):
        layout = world.new_layout()
        net.start_episode()
        for position in world.walk():
            obj = layout.get(int(position))
            y = net.step(world.input(position, obj), position, obj is not None, slow=False)
            firing.append(y); positions.append(position); objects.append(-1 if obj is None else obj)
    return np.array(firing), np.array(positions), np.array(objects)


def weight_shares(net):
    """How much of each neuron's (unit-length) weight vector sits on location vs object inputs."""
    n_loc = net.cfg.n_location_inputs
    f_loc = (net.W[:, :n_loc] ** 2).sum(1)
    f_obj = (net.W[:, n_loc:] ** 2).sum(1)
    return f_loc, f_obj


def label(mean_firing, f_obj):
    labels = np.full(len(f_obj), "silent", dtype=object)
    active = mean_firing > SILENT_BELOW
    labels[active & (f_obj < PLACE_MAX)] = "place"
    labels[active & (f_obj > OBJECT_MIN)] = "object"
    labels[active & (f_obj >= PLACE_MAX) & (f_obj <= OBJECT_MIN)] = "mixed"
    return labels


def firing_map(firing, positions, n_positions):
    return np.array([firing[positions == p].mean(0) if np.any(positions == p) else np.zeros(firing.shape[1])
                     for p in range(n_positions)])


def measure_cells(net, world, n_episodes=30):
    """Label every neuron and compute the firing checks."""
    cfg = net.cfg
    steps = cfg.steps_per_episode
    firing, positions, objects = record_activity(net, world, n_episodes)
    mean_firing = firing.mean(0)
    f_loc, f_obj = weight_shares(net)
    labels = label(mean_firing, f_obj)

    # place-field stability: odd vs even test episodes
    episode_of_step = np.repeat(np.arange(n_episodes), steps)
    maps = [firing_map(firing[episode_of_step % 2 == half], positions[episode_of_step % 2 == half], cfg.n_positions)
            for half in (0, 1)]
    a, b = (m - m.mean(0) for m in maps)
    stability = (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)
    stability[mean_firing < SILENT_BELOW] = 0

    # object selectivity
    per_object = np.array([firing[objects == m].mean(0) if np.any(objects == m) else np.zeros(cfg.n_neurons)
                           for m in range(cfg.n_objects_total)])
    object_selectivity = per_object.max(0) / (per_object.sum(0) + 1e-9)

    # what each neuron prefers, read off its slow weights
    position_drive = net.W[:, :cfg.n_location_inputs] @ world.location_code.T     # (neurons, positions)
    object_drive = net.W[:, cfg.n_location_inputs:] @ world.object_code.T        # (neurons, objects)

    return dict(labels=labels, mean_firing=mean_firing, f_loc=f_loc, f_obj=f_obj,
                stability=stability, object_selectivity=object_selectivity,
                preferred_position=position_drive.argmax(1), preferred_object=object_drive.argmax(1),
                position_drive=position_drive, object_drive=object_drive)


def count(labels):
    return {k: int((labels == k).sum()) for k in ("place", "object", "mixed", "silent")}
