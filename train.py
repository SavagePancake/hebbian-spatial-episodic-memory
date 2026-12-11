"""
Training: run episodes, and after each one ask the network where every object it saw is.

    python train.py              # trains one network (seed 0) and prints progress
"""
import numpy as np

from config import Config
from network import MemoryNetwork
from world import World, ring_distance


def run_episode(net, world, layout, slow=True):
    """Walk the track for one episode, learning at every step.
    Returns {object: position where it was last seen}."""
    last_seen = {}
    net.start_episode()
    for position in world.walk():
        obj = layout.get(int(position))                 # the object on this spot, if any
        x = world.input(position, obj)
        net.step(x, position, obj is not None, slow=slow)
        if obj is not None:
            last_seen[obj] = int(position)
    return last_seen


def where_is(net, world, obj, use_links=True):
    """Ask 'where is object obj?' with the object alone as the cue. Returns a position."""
    return net.decode(net.recall(world.input(obj=obj), use_links))


def recall_test(net, world, last_seen, use_links=True):
    """Ask about every object seen this episode. An answer counts as correct if it is within
    2 positions of where the object was. Returns the fraction correct."""
    errors = [ring_distance(where_is(net, world, obj, use_links), true_position, world.cfg.n_positions)
              for obj, true_position in last_seen.items()]
    return float(np.mean(np.array(errors) <= 2))


def train(cfg=Config(), verbose=False):
    """Train one network. Returns the network, its world, and the recall score of every episode."""
    rng = np.random.default_rng(cfg.seed)
    world = World(cfg, rng)
    net = MemoryNetwork(cfg, rng)
    history = []
    for episode in range(cfg.n_episodes):
        last_seen = run_episode(net, world, world.new_layout())
        if last_seen:
            history.append(dict(episode=episode, n_questions=len(last_seen),
                                with_links=recall_test(net, world, last_seen, use_links=True),
                                without_links=recall_test(net, world, last_seen, use_links=False)))
        if verbose and (episode + 1) % 50 == 0:
            recent = history[-50:]
            print(f"episode {episode + 1:3d}   recall (last 50 episodes): "
                  f"{np.mean([h['with_links'] for h in recent]):.0%} with fast links, "
                  f"{np.mean([h['without_links'] for h in recent]):.0%} without")
    return net, world, history


if __name__ == "__main__":
    train(Config(), verbose=True)
