"""
The memory network: 400 identical neurons. Nothing here says which neuron should become a
place cell or an object cell; that is measured after training (cells.py).

Three sets of connections, all learned with local Hebbian rules:

    W  (400 x 96)   slow weights, input -> memory      learned a little at every step
    R  (400 x 400)  fast links,   memory -> memory     written in one shot, never reset
    U  (60 x 400)   decoder,      memory -> position   learned slowly, used only to read out answers

One time step (see MemoryNetwork.step):
    1. drive  h = W x - theta                (each neuron adds up input x weight, minus its threshold)
    2. compete: only the top 20 fire, graded by how far they beat the 21st
    3. learn: W, thresholds, decoder U, fast links R
"""
import numpy as np


def top_k(drive, k):
    """k-winners-take-all. The k neurons with the highest drive fire; everyone else is 0.
    Firing = (drive - cut-off) / (best drive - cut-off), where the cut-off is the (k+1)-th
    highest drive, so the strongest neuron fires at 1."""
    order = np.argpartition(drive, -(k + 1))
    winners = order[-k:]
    cutoff = drive[order[-(k + 1)]]
    firing = np.zeros_like(drive)
    above = drive[winners] - cutoff
    best = above.max()
    firing[winners] = above / best if best > 0 else 1.0
    return firing


class MemoryNetwork:
    def __init__(self, cfg, rng):
        self.cfg = cfg
        n, d = cfg.n_neurons, cfg.n_inputs
        W = rng.random((n, d))                                    # random positive weights ...
        self.W = W / np.linalg.norm(W, axis=1, keepdims=True)     # ... each neuron's row scaled to length 1
        self.theta = np.zeros(n)                                  # firing thresholds
        self.rate = np.full(n, cfg.n_winners / n)                 # how often each neuron fires (running average)
        self.R = np.zeros((n, n))                                 # fast links: R[i, j] = link from j to i
        self.U = np.zeros((cfg.n_positions, n))                   # decoder: U[p, j] = neuron j's vote for position p
        self.trace = np.zeros(n)                                  # who fired recently (for the fast links)

    # ------------------------------------------------------------------ one step
    def fire(self, x):
        """Steps 1-2: drive, then only the top k fire."""
        return top_k(self.W @ x - self.theta, self.cfg.n_winners)

    def learn(self, x, y, position, object_in_view, slow=True):
        """Step 3. With slow=False only the fast links learn (used when testing)."""
        winners = np.flatnonzero(y)
        if slow:
            self._learn_slow_weights(x, y, winners, object_in_view)
            self._update_thresholds(y)
            self._learn_decoder(y, winners, position)
        self._learn_fast_links(y, winners)

    def step(self, x, position, object_in_view, slow=True):
        y = self.fire(x)
        self.learn(x, y, position, object_in_view, slow)
        return y

    def start_episode(self):
        self.trace[:] = 0

    # ------------------------------------------------------------------ learning rules
    def _learn_slow_weights(self, x, y, winners, object_in_view):
        """Hebbian (instar) rule: each winner moves its weights toward the input, in
        proportion to how strongly it fired, then rescales them to length 1.
            w  <-  normalize( w + lr * y * (x - w) )
        Over many wins, a neuron's weights become the average of the inputs it won on."""
        cfg = self.cfg
        lr = cfg.lr_slow * (cfg.object_boost if object_in_view else 1.0)
        w = self.W[winners] + lr * y[winners, None] * (x[None, :] - self.W[winners])
        self.W[winners] = w / np.linalg.norm(w, axis=1, keepdims=True)

    def _update_thresholds(self, y):
        """Homeostasis: a neuron that fires too often (> rate_high) gets a higher threshold;
        one that almost never fires (< rate_low) gets a lower one. In between, nothing changes."""
        cfg = self.cfg
        self.rate += ((y > 0) - self.rate) / cfg.rate_window
        too_often = np.maximum(self.rate - cfg.rate_high, 0)
        too_rarely = np.maximum(cfg.rate_low - self.rate, 0)
        self.theta += cfg.lr_threshold * (too_often - too_rarely) * cfg.n_neurons / cfg.n_winners
        np.clip(self.theta, -cfg.threshold_limit, cfg.threshold_limit, out=self.theta)

    def _learn_decoder(self, y, winners, position):
        """Each winner's column of U moves a little toward the current position (a one-hot
        vector), so it ends up as a vote for where that neuron usually fires. All votes fade slowly."""
        cfg = self.cfg
        here = np.zeros(cfg.n_positions)
        here[position] = 1
        self.U *= (1 - cfg.decoder_decay)
        self.U[:, winners] += cfg.lr_decoder * (here[:, None] - self.U[:, winners]) * y[None, winners]

    def _learn_fast_links(self, y, winners):
        """One-shot Hebbian binding. Each winner j rewrites its outgoing links halfway toward
        the neurons active now or a step ago (the trace):
            R[:, j]  <-  R[:, j] + lr_fast * (trace - R[:, j])
        So 'object 9's cell' gets linked to the place cells that were firing when object 9 was seen."""
        cfg = self.cfg
        self.trace = np.maximum(y, cfg.trace_decay * self.trace)
        self.R[:, winners] += cfg.lr_fast * (self.trace[:, None] - self.R[:, winners])
        self.R[winners, winners] = 0.0                            # no link from a neuron to itself

    # ------------------------------------------------------------------ recall
    def recall(self, cue, use_links=True):
        """Present only an object (no location). The cue fires its neurons; then, for a few rounds,
        neurons fire from the cue plus the fast links of whoever fired last round."""
        cfg = self.cfg
        cue_drive = self.W @ cue
        y = top_k(cue_drive - self.theta, cfg.n_winners)
        if not use_links:
            return y
        for _ in range(cfg.recall_rounds):
            from_links = self.R @ y / (y.sum() + 1e-9)
            y = top_k(cue_drive + cfg.link_strength * from_links - self.theta, cfg.n_winners)
        return y

    def decode(self, y):
        """Add up the firing neurons' votes (U y) and pick the position with the most."""
        return int(np.argmax(self.U @ y))
