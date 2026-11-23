"""Train/validation splits.

Consecutive file names come from the same flight trajectory and stay correlated up to
a gap of about 50 images (dev/01_dataset.md §7), so images are split in groups of 50.
"""
import numpy as np

from src.constants import NUM_TRAIN, WEATHER_BLOCKS


def make_groups(group_size: int = 50) -> list[list[int]]:
    """Consecutive, non-overlapping groups; group boundaries align with weather blocks."""
    return [list(range(s, min(s + group_size, NUM_TRAIN))) for s in range(0, NUM_TRAIN, group_size)]


def make_folds(n_folds: int = 5, group_size: int = 50, seed: int = 42) -> list[tuple[list[int], list[int]]]:
    """GroupKFold over 50-image groups, balanced by weather.

    The groups of each weather block are shuffled with `seed` and dealt round-robin
    into folds, so every fold receives the same number of images from each weather.
    Returns [(train_ids, val_ids), ...].
    """
    # 1. deal the 20 groups of each weather block to the 5 folds (4 groups = 200 images per weather per fold)
    rng = np.random.default_rng(seed)
    fold_groups = [[] for _ in range(n_folds)]
    for a, b in WEATHER_BLOCKS.values():
        groups = [g for g in make_groups(group_size) if a <= g[0] < b]
        for k, gi in enumerate(rng.permutation(len(groups))):
            fold_groups[k % n_folds].append(groups[gi])

    # 2. fold k validates on its own groups and trains on all other images (no group is shared)
    folds = []
    for k in range(n_folds):
        val = sorted(i for g in fold_groups[k] for i in g)
        val_set = set(val)
        train = [i for i in range(NUM_TRAIN) if i not in val_set]
        folds.append((train, val))
    return folds


def make_lowo_folds() -> list[tuple[str, list[int], list[int]]]:
    """Leave-one-weather-out: validation is one whole 1000-image weather block.
    Returns [(weather, train_ids, val_ids), ...]. Used from week 3."""
    out = []
    for name, (a, b) in WEATHER_BLOCKS.items():
        val = list(range(a, b))
        train = [i for i in range(NUM_TRAIN) if not a <= i < b]
        out.append((name, train, val))
    return out


def get_fold(cfg, fold: int) -> tuple[list[int], list[int]]:
    """(train_ids, val_ids) of one fold of the configured grouped split."""
    # The split has its own seed so that changing the training seed keeps the same folds.
    # Runs up to E07a used cfg.seed = 42 for both; split_seed defaults to 42 to keep their folds.
    split_seed = cfg.data.get("split_seed", 42)
    folds = make_folds(cfg.data.n_folds, cfg.data.group_size, split_seed)
    return folds[fold]
