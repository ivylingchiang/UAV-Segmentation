from pathlib import Path

import cv2
import numpy as np

from src.data.cache import CacheReader, build_cache
from src.data.dataset import UAVDataset, UAVTestDataset

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "datasets" / "UAV_dataset"


def _fake_dataset(root: Path, n_train=3, n_test=2, h=6, w=8):
    rng = np.random.default_rng(0)
    for sub in ("train/imgs", "train/masks", "test/imgs"):
        (root / sub).mkdir(parents=True)
    for i in range(n_train):
        cv2.imwrite(str(root / f"train/imgs/{i}.png"), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        cv2.imwrite(str(root / f"train/masks/{i}.png"), rng.integers(0, 16, (h, w), dtype=np.uint8))
    for i in range(4000, 4000 + n_test):
        cv2.imwrite(str(root / f"test/imgs/{i}.png"), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_cache_matches_png(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "cache"
    _fake_dataset(data)
    build_cache(str(data), str(cache), workers=2)
    plain = UAVDataset(str(data), [0, 1, 2])
    cached = UAVDataset(str(data), [0, 1, 2], cache_dir=str(cache))
    for k in range(3):
        a, b = plain[k], cached[k]
        assert np.array_equal(a["image"], b["image"]) and np.array_equal(a["mask"], b["mask"])
    t_plain, t_cached = UAVTestDataset(str(data), ids=[4000, 4001]), UAVTestDataset(str(data), ids=[4000, 4001], cache_dir=str(cache))
    assert np.array_equal(t_plain[1]["image"], t_cached[1]["image"])


def test_cache_reader_is_picklable(tmp_path):
    import pickle
    data, cache = tmp_path / "data", tmp_path / "cache"
    _fake_dataset(data)
    build_cache(str(data), str(cache), workers=1)
    r = CacheReader(str(cache))
    r.read("train_images", 0)                  # opens a memmap
    r2 = pickle.loads(pickle.dumps(r))         # DataLoader workers receive a copy without it
    assert np.array_equal(r.read("train_masks", 2), r2.read("train_masks", 2))
