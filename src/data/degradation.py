"""Select degraded test images by an image statistic only (dev/e04_implementation.md §3).

The degradation score is the global contrast (RGB std on a 160x120 thumbnail, as in
dev/01_dataset.md §8). The threshold comes from the training set alone (a low percentile of
the training contrasts), so neither file names nor the test weather blocks are used.
The list is ordered from mild (higher contrast) to dense (lower contrast) for the curriculum.
"""
import json
from pathlib import Path

import numpy as np

from src.constants import NUM_TRAIN, TEST_IDS
from src.data.cache import CacheReader
from src.data.dataset import read_image
from src.data.weather import color_stats


def degradation_score(img: np.ndarray) -> float:
    """Global contrast; lower means more degraded."""
    return float(color_stats(img)[0])


def _contrasts(root: str, split: str, ids, cache_dir: str | None) -> np.ndarray:
    cache = CacheReader(cache_dir) if cache_dir else None
    key = f"{split}_images"
    out = []
    for i in ids:
        img = cache.read(key, i) if cache else read_image(Path(root) / split / "imgs" / f"{i}.png")
        out.append(degradation_score(img))
    return np.array(out)


def select_degraded(root: str, train_percentile: float = 2.0, cache_dir: str | None = None) -> dict:
    train = _contrasts(root, "train", range(NUM_TRAIN), cache_dir)
    threshold = float(np.percentile(train, train_percentile))
    test_ids = list(TEST_IDS)
    test = _contrasts(root, "test", test_ids, cache_dir)
    chosen = [(i, c) for i, c in zip(test_ids, test) if c < threshold]
    chosen.sort(key=lambda t: -t[1])                    # mild (higher contrast) first
    return {
        "rule": f"test contrast < training-set percentile {train_percentile}",
        "train_percentile": train_percentile,
        "threshold": round(threshold, 4),
        "ids": [int(i) for i, _ in chosen],
        "contrast": [round(float(c), 4) for _, c in chosen],
    }


def load_degraded(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
