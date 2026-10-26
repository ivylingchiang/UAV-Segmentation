"""Curriculum sampling for v4 fine-tuning (dev/e04_implementation.md §5.2).

Schedules are lists of [epoch, value] nodes interpolated linearly in training progress
t = epoch - 1 + step / steps_per_epoch (t in [0, epochs]).

The sampler runs in the main process and yields keys (source, index, t), so every sample
carries its own schedule position; nothing has to be shared with DataLoader workers (which
keep stale copies of the dataset when persistent_workers=True).
"""
import numpy as np


def interp(schedule, t: float) -> float:
    """Piecewise-linear value of a [[t0, v0], [t1, v1], ...] schedule; constant outside."""
    if schedule is None:
        return 0.0
    if isinstance(schedule, (int, float)):
        return float(schedule)
    ts = [float(a) for a, _ in schedule]
    vs = [float(b) for _, b in schedule]
    return float(np.interp(t, ts, vs))


class CurriculumSampler:
    """Yields ("train", i, t) keys over a shuffled pass of the training set; with a pseudo set,
    each position is replaced by ("pseudo", j, t) with probability share(t), where j is drawn
    from the first difficulty(t) fraction of the pseudo images (ordered mild -> dense).

    The epoch length stays len(train), so steps per epoch do not change."""

    def __init__(self, n_train: int, n_pseudo: int = 0, share=None, difficulty=None, seed: int = 0):
        self.n_train, self.n_pseudo = n_train, n_pseudo
        self.share, self.difficulty = share, difficulty
        self.seed, self.epoch = seed, 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return self.n_train

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        order = rng.permutation(self.n_train)
        for k, i in enumerate(order):
            t = self.epoch - 1 + k / self.n_train
            if self.n_pseudo and rng.random() < interp(self.share, t):
                pool = max(1, int(round(interp(self.difficulty, t) * self.n_pseudo)))
                yield ("pseudo", int(rng.integers(pool)), t)
            else:
                yield ("train", int(i), t)
