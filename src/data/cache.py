"""Decode the PNG dataset once into uint8 numpy memmaps.

Training on Kaggle (4 CPUs) was limited by PNG decoding (E01: a T4 epoch took 128 s vs 167 s on
an M5 Pro). With the cache, DataLoader workers only crop and augment arrays.

Layout of <cache_dir>:
    train_images.npy  (N_train, H, W, 3) uint8
    train_masks.npy   (N_train, H, W)    uint8
    test_images.npy   (N_test,  H, W, 3) uint8
    manifest.json     shapes and id ranges; written last, so its presence marks a complete cache
"""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.utils.logger import get_logger

MANIFEST = "manifest.json"


def _ids(folder: Path) -> list[int]:
    return sorted(int(p.stem) for p in folder.glob("*.png"))


def _fill(array: np.ndarray, paths: list[Path], reader, workers: int) -> None:
    def work(k):
        array[k] = reader(paths[k])
    with ThreadPoolExecutor(workers) as pool:       # cv2 releases the GIL while decoding
        list(pool.map(work, range(len(paths))))
    array.flush()


def _rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _gray(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def required_bytes(root: str) -> int:
    root = Path(root)
    sample = _rgb(next((root / "train" / "imgs").glob("*.png")))
    h, w = sample.shape[:2]
    n_train, n_test = len(_ids(root / "train" / "imgs")), len(_ids(root / "test" / "imgs"))
    return h * w * (4 * n_train + 3 * n_test)


def is_valid(cache_dir: str) -> bool:
    return (Path(cache_dir) / MANIFEST).exists()


def build_cache(root: str, cache_dir: str, workers: int = 8) -> Path:
    """Create the cache if it does not exist yet. File names must be consecutive integers
    (train 0..N-1, test starting at any offset), as in UAV_dataset."""
    root, out = Path(root), Path(cache_dir)
    if is_valid(out):
        return out
    out.mkdir(parents=True, exist_ok=True)
    need = required_bytes(root)
    free = shutil.disk_usage(out).free
    if free < need * 1.05:
        raise OSError(f"cache needs {need / 1e9:.1f} GB but only {free / 1e9:.1f} GB is free in {out}")
    log = get_logger()
    manifest = {}
    for split, sub, reader, channels in [("train_images", "train/imgs", _rgb, 3),
                                         ("train_masks", "train/masks", _gray, 0),
                                         ("test_images", "test/imgs", _rgb, 3)]:
        ids = _ids(root / sub)
        assert ids == list(range(ids[0], ids[0] + len(ids))), f"{sub}: file names are not consecutive"
        first = reader(root / sub / f"{ids[0]}.png")
        shape = (len(ids), *first.shape)
        arr = np.lib.format.open_memmap(out / f"{split}.npy", mode="w+", dtype=np.uint8, shape=shape)
        _fill(arr, [root / sub / f"{i}.png" for i in ids], reader, workers)
        manifest[split] = {"shape": list(shape), "first_id": ids[0]}
        log.info(f"cache: {split} {shape} written")
        del arr
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return out


class CacheReader:
    """Lazily opens the memmaps (once per DataLoader worker) and returns copies of single items."""

    def __init__(self, cache_dir: str):
        self.dir = Path(cache_dir)
        self.manifest = json.loads((self.dir / MANIFEST).read_text())
        self._arrays = {}

    def _get(self, split: str) -> np.ndarray:
        if split not in self._arrays:
            self._arrays[split] = np.load(self.dir / f"{split}.npy", mmap_mode="r")
        return self._arrays[split]

    def read(self, split: str, file_id: int) -> np.ndarray:
        return np.array(self._get(split)[file_id - self.manifest[split]["first_id"]])

    def __getstate__(self):
        # Memmaps are reopened in each worker instead of being pickled.
        return {"dir": self.dir, "manifest": self.manifest, "_arrays": {}}
