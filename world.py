"""
The world: a ring track, objects placed on it, and an agent that random-walks.

At every step the network gets one input vector of 96 numbers:

    x = [ location code of where the agent is  (36 numbers) ;
          object code of the object here, or 0s (60 numbers) ]

Each half has length 1, so neither can outweigh the other just by being bigger.
"""
import numpy as np


def ring_distance(a, b, n_positions):
    """Steps between two positions going the short way around the ring."""
    d = np.abs(a - b) % n_positions
    return np.minimum(d, n_positions - d)


def make_location_code(cfg):
    """One 36-number pattern per position, like a set of grid cells.

    For each wavelength and phase: max(0, cos(2*pi*position/wavelength + phase))^2.
    Nearby positions get similar patterns. Each pattern is scaled to length 1.
    """
    positions = np.arange(cfg.n_positions)
    features = []
    for wavelength in cfg.grid_periods:
        for j in range(cfg.grid_phases):
            phase = 2 * np.pi * j / cfg.grid_phases
            features.append(np.maximum(0, np.cos(2 * np.pi * positions / wavelength + phase)) ** 2)
    code = np.array(features).T                                    # (positions, 36)
    return code / np.linalg.norm(code, axis=1, keepdims=True)


def make_object_code(cfg, rng):
    """One pattern per object: 6 random lines out of 60 switched on, scaled to length 1."""
    code = np.zeros((cfg.n_objects_total, cfg.object_inputs))
    for m in range(cfg.n_objects_total):
        code[m, rng.choice(cfg.object_inputs, cfg.object_active, replace=False)] = 1
    return code / np.linalg.norm(code, axis=1, keepdims=True)    # (objects, 60)


class World:
    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.location_code = make_location_code(cfg)
        self.object_code = make_object_code(cfg, rng)
        # The layout used when objects never move. It is drawn in every run, so that the
        # random numbers after it are the same whichever way objects behave.
        self.fixed_layout = self._random_layout()

    def _random_layout(self):
        """Pick which objects appear and where, keeping them a few positions apart."""
        cfg, rng = self.cfg, self.rng
        objects = rng.choice(cfg.n_objects_total, cfg.n_objects_per_episode, replace=False)
        while True:
            spots = rng.choice(cfg.n_positions, cfg.n_objects_per_episode, replace=False)
            gaps = ring_distance(spots[:, None], spots[None, :], cfg.n_positions)
            np.fill_diagonal(gaps, cfg.n_positions)
            if gaps.min() >= cfg.min_object_gap:
                break
        return dict(zip(spots.tolist(), objects.tolist()))          # {position: object}

    def new_layout(self):
        """Where the objects are this episode."""
        return self._random_layout() if self.cfg.objects_move else dict(self.fixed_layout)

    def input(self, position=None, obj=None):
        """The 96-number input. Leave out the position to get an object-only cue for recall."""
        x = np.zeros(self.cfg.n_inputs)
        if position is not None:
            x[:self.cfg.n_location_inputs] = self.location_code[position]
        if obj is not None:
            x[self.cfg.n_location_inputs:] = self.object_code[obj]
        return x

    def walk(self):
        """Positions visited in one episode. Each step moves left, stays or moves right;
        the walk keeps its last move with probability keep_direction."""
        cfg, rng = self.cfg, self.rng
        positions = np.empty(cfg.steps_per_episode, int)
        position = rng.integers(cfg.n_positions)
        move = rng.integers(3) - 1                                    # -1 left, 0 stay, +1 right
        for t in range(cfg.steps_per_episode):
            if rng.random() > cfg.keep_direction:
                move = rng.integers(3) - 1
            position = (position + move) % cfg.n_positions
            positions[t] = position
        return positions
