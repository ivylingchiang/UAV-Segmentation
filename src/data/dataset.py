"""Datasets for UAV_dataset (train/imgs, train/masks, test/imgs).

Images are read from PNG files, or from the uint8 memmap cache (src/data/cache.py) when
`cache_dir` is given; both paths return identical arrays.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.constants import NUM_CLASSES, TEST_IDS
from src.data.cache import CacheReader

cv2.setNumThreads(0)  # avoid oversubscription inside DataLoader workers


def read_image(path: Path) -> np.ndarray:
    """H x W x 3 uint8 RGB image (OpenCV reads BGR, so the channels are swapped)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    # Grayscale read keeps the exact label values; never resize masks with interpolation.
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask


class UAVDataset(Dataset):
    """Labeled images. Returns dict(image=FloatTensor[3,H,W], mask=LongTensor[H,W], index=int,
    weathered=bool, pseudo=False).

    Items are addressed by position i, or by a key (source, i, t) from src.data.sampler, where t is
    the training progress used by scheduled augmentations.
    weather: callable (image, mask, index, t) -> (image, applied), e.g. src.data.weather.WeatherAug or
    FixedWeather; applied to the full-resolution image before `transform` (the depth estimate and
    FDA need the whole frame).
    return_clean: also return the same crop without weather as "clean" (E25); `transform` must then
    be built with clean_target=True so that both share the geometric parameters.
    """

    def __init__(self, root: str, ids: list[int], transform=None, cache_dir: str | None = None,
                 weather=None, return_clean: bool = False):
        self.root = Path(root)
        self.ids = list(ids)
        self.transform = transform
        self.cache = CacheReader(cache_dir) if cache_dir else None
        self.weather = weather
        self.return_clean = return_clean

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        i, t = (key[1], key[2]) if isinstance(key, tuple) else (key, None)
        idx = self.ids[i]
        # 1. load the full-resolution image and mask (PNG or memmap cache)
        if self.cache is not None:
            image = self.cache.read("train_images", idx)
            mask = self.cache.read("train_masks", idx)
        else:
            image = read_image(self.root / "train" / "imgs" / f"{idx}.png")
            mask = read_mask(self.root / "train" / "masks" / f"{idx}.png")
        assert mask.max() < NUM_CLASSES, f"unexpected label in mask {idx}"
        # 2. optional synthetic weather on the whole frame (earlier experiments only)
        clean, weathered = image, False
        if self.weather is not None:
            image, weathered = self.weather(image, mask, idx, t)
        extra = {"clean": clean} if self.return_clean else {}
        # 3. joint augmentation of image and mask (crop, flip, jitter), normalization, tensor conversion
        if self.transform is not None:
            out = self.transform(image=image, mask=mask, **extra)
            image, mask = out["image"], out["mask"]
            extra = {k: out[k] for k in extra}
        return {"image": image, "mask": torch.as_tensor(np.asarray(mask), dtype=torch.long), "index": idx,
                "weathered": weathered, "pseudo": False, **extra}


class UAVPseudoDataset(Dataset):
    """Test images with pseudo-labels (v4, E42): <pseudo_dir>/<id>.png holds labels 0-15 and 255
    for pixels left out (low confidence or removed classes). `ids` are ordered mild -> dense, so
    the curriculum sampler can restrict itself to a prefix. Same item layout as UAVDataset."""

    def __init__(self, root: str, pseudo_dir: str, ids: list[int], transform=None, cache_dir: str | None = None):
        self.root, self.pseudo_dir = Path(root), Path(pseudo_dir)
        self.ids = list(ids)
        self.transform = transform
        self.cache = CacheReader(cache_dir) if cache_dir else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        i = key[1] if isinstance(key, tuple) else key
        idx = self.ids[i]
        if self.cache is not None:
            image = self.cache.read("test_images", idx)
        else:
            image = read_image(self.root / "test" / "imgs" / f"{idx}.png")
        mask = read_mask(self.pseudo_dir / f"{idx}.png")
        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        return {"image": image, "mask": torch.as_tensor(np.asarray(mask), dtype=torch.long), "index": idx,
                "weathered": False, "pseudo": True}


class MixedDataset(Dataset):
    """Dispatches ("train", i, t) / ("pseudo", j, t) keys from CurriculumSampler."""

    def __init__(self, train: Dataset, pseudo: Dataset | None = None):
        self.sources = {"train": train, "pseudo": pseudo}

    def __len__(self):
        return len(self.sources["train"])

    def __getitem__(self, key):
        return self.sources[key[0]][key]


class UAVTestDataset(Dataset):
    """Unlabeled test images 4000-4999. Returns dict(image, name)."""

    def __init__(self, root: str, transform=None, ids=TEST_IDS, cache_dir: str | None = None):
        self.root = Path(root)
        self.ids = list(ids)
        self.transform = transform
        self.cache = CacheReader(cache_dir) if cache_dir else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = f"{self.ids[i]}.png"
        if self.cache is not None:
            image = self.cache.read("test_images", self.ids[i])
        else:
            image = read_image(self.root / "test" / "imgs" / name)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return {"image": image, "name": name}
