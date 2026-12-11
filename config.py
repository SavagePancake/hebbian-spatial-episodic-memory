"""
Every setting of the world, the network and the experiment, in one place.

Change a setting by making a copy:
    from config import Config
    cfg = Config(seed=1, objects_move=False)
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # ---------------- the world ----------------
    n_positions: int = 60                            # positions on the ring track (59 is next to 0)
    grid_periods: tuple = (60, 30, 20, 15, 12, 10)   # wavelengths of the location code ...
    grid_phases: int = 6                             # ... each at 6 phases: 6 x 6 = 36 location inputs
    n_objects_total: int = 12                        # objects that exist
    n_objects_per_episode: int = 6                   # objects placed on the track each episode
    object_inputs: int = 60                          # object input lines
    object_active: int = 6                           # lines each object turns on
    min_object_gap: int = 4                          # placed objects are at least this many positions apart
    objects_move: bool = True                        # False = the same layout every episode (control run)

    # ---------------- the walk ----------------
    n_episodes: int = 400
    steps_per_episode: int = 300
    keep_direction: float = 0.8                      # chance the random walk keeps its last move

    # ---------------- the memory network ----------------
    n_neurons: int = 400                             # memory neurons, all identical at the start
    n_winners: int = 20                              # how many fire at each step

    # slow weights W (input -> memory): learned a little at every step
    lr_slow: float = 0.02
    object_boost: float = 5.0                        # lr_slow is multiplied by this when an object is in view

    # thresholds: keep every neuron in use without forcing equal use
    lr_threshold: float = 0.001
    threshold_limit: float = 0.5                     # thresholds stay within +-0.5
    rate_low: float = 0.005                          # firing less often than this -> threshold falls
    rate_high: float = 0.15                          # firing more often than this -> threshold rises
    rate_window: float = 2000.0                      # steps averaged when measuring how often a neuron fires

    # fast links R (memory -> memory): written in one shot, never reset
    lr_fast: float = 0.5
    trace_decay: float = 0.6                         # a neuron that fired one step ago still counts at 0.6

    # decoder U (memory -> position): learned slowly, fades very slowly
    lr_decoder: float = 0.002
    decoder_decay: float = 1e-4

    # ---------------- recall ----------------
    recall_rounds: int = 10                          # rounds of "fire -> follow the fast links -> fire"
    link_strength: float = 2.0                       # how much the fast links count during recall

    seed: int = 0

    # sizes that follow from the settings above
    @property
    def n_location_inputs(self):
        return len(self.grid_periods) * self.grid_phases          # 36

    @property
    def n_inputs(self):
        return self.n_location_inputs + self.object_inputs        # 96
