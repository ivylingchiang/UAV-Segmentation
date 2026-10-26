from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import load_config
from src.data.dataset import UAVDataset
from src.data.transforms import build_transforms
from src.data.weather import FixedWeather, color_stats, load_params, pseudo_depth, synthesize
from src.losses.seg_losses import IGNORE_INDEX, consistency_kl
from src.models.factory import forward_tta

ROOT = Path(__file__).resolve().parents[1]
CALIB = str(ROOT / "configs/weather/calib.json")


def _scene(h=120, w=160, seed=0):
    """Bright flat sky band on top (class 0) over a textured scene with two other classes."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    img[: h // 3] = 220
    mask = np.full((h, w), 2, np.uint8)
    mask[: h // 3] = 0
    mask[h // 2:, : w // 2] = 5
    return img, mask


def test_synthesis_shape_range_and_mask_untouched():
    img, mask = _scene()
    mask_before = mask.copy()
    for method, kind in [("physics", "fog"), ("physics", "dust"), ("alt", "fog"), ("albu", "fog")]:
        out = synthesize(img, kind, 3, np.random.default_rng(0), method, load_params(CALIB))
        assert out.shape == img.shape and out.dtype == np.uint8
        assert np.array_equal(mask, mask_before)


def test_synthesis_does_not_depend_on_labels():
    """The haze must not encode the labels (dev/e03_implementation.md §16.6)."""
    img, mask = _scene()
    other = np.random.default_rng(1).integers(0, 16, mask.shape, dtype=np.uint8)
    for kind in ("fog", "dust"):
        fw = FixedWeather(kind, 3, calib=CALIB)
        assert np.array_equal(fw(img, mask, 5)[0], fw(img, other, 5)[0])


def test_fixed_weather_is_deterministic():
    img, mask = _scene()
    fw = FixedWeather("fog", 3, calib=CALIB)
    a, applied = fw(img, mask, 17)
    b, _ = fw(img, mask, 17)
    assert applied and np.array_equal(a, b)
    c, _ = fw(img, mask, 18)
    assert not np.array_equal(a, c)


def test_contrast_decreases_with_severity():
    img, mask = _scene()
    params = load_params(CALIB)
    for kind in ("fog", "dust"):
        contrast = [color_stats(synthesize(img, kind, s, np.random.default_rng(0), "physics", params))[0]
                    for s in (1, 3, 5)]
        assert contrast[0] > contrast[1] > contrast[2], (kind, contrast)


def test_pseudo_depth():
    img, mask = _scene()
    d = pseudo_depth(img.astype(np.float32) / 255)
    assert d.min() >= 0 and d.max() <= 1
    assert d[5: mask.shape[0] // 3 - 10].mean() > 0.75        # bright flat band on top is far (edges blurred)
    assert d[-1].mean() < d[mask.shape[0] // 2].mean()        # bottom rows are nearer


def _fake_root(tmp_path, h=64, w=80):
    img, mask = _scene(h, w)
    for sub in ("train/imgs", "train/masks"):
        (tmp_path / sub).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "train/imgs/0.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tmp_path / "train/masks/0.png"), mask)
    return tmp_path


def _cfg(crop=(32, 48)):
    return load_config(str(ROOT / "configs/e20b_weather.yaml"), [f"input.train_crop=[{crop[0]}, {crop[1]}]"])


def test_dataset_without_weather_is_unchanged(tmp_path):
    root = _fake_root(tmp_path)
    cfg = _cfg()
    plain = UAVDataset(str(root), [0], build_transforms(cfg, "val"))[0]
    none = UAVDataset(str(root), [0], build_transforms(cfg, "val"), weather=None)[0]
    assert torch.equal(plain["image"], none["image"]) and not plain["weathered"]


def test_clean_target_shares_geometry(tmp_path):
    """With an inverting 'weather', the adverse crop must be the inverse of the clean crop:
    same random crop and flip for both targets."""
    root = _fake_root(tmp_path)
    cfg = _cfg()
    invert = lambda image, mask, index, t=None: (255 - image, True)  # noqa: E731
    ds = UAVDataset(str(root), [0], build_transforms(cfg, "train", clean_target=True), weather=invert,
                    return_clean=True)
    mean = torch.tensor(cfg.input.mean)[:, None, None] * 255
    std = torch.tensor(cfg.input.std)[:, None, None] * 255
    for _ in range(5):
        item = ds[0]
        adv, clean = item["image"] * std + mean, item["clean"] * std + mean
        assert item["weathered"]
        # brightness/contrast/HSV jitter apply equally to both, so only check the inversion relation loosely
        corr = np.corrcoef(adv.flatten().numpy(), clean.flatten().numpy())[0, 1]
        assert corr < -0.8, corr


def test_consistency_kl():
    torch.manual_seed(0)
    logits = torch.randn(2, 16, 8, 8)
    masks = torch.zeros(2, 8, 8, dtype=torch.long)
    assert consistency_kl(logits, logits, masks).abs() < 1e-6
    other = torch.randn(2, 16, 8, 8)
    assert consistency_kl(logits, other, masks) > 0
    ignored = torch.full_like(masks, IGNORE_INDEX)
    assert consistency_kl(logits, other, ignored) == 0


class _Pointwise(nn.Module):
    """1x1 conv: equivariant to horizontal flips, so hflip TTA must not change the prediction."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 1)

    def forward(self, x):
        return {"logits": self.conv(x), "presence": None}


def test_hflip_tta_on_flip_equivariant_model():
    torch.manual_seed(0)
    model = _Pointwise().eval()
    x = torch.randn(1, 3, 600, 800)
    with torch.no_grad():
        plain = forward_tta(model, x, 32)["logits"].log_softmax(1)
        tta = forward_tta(model, x, 32, ["hflip"])["logits"]
    assert torch.allclose(plain, tta, atol=1e-4)
