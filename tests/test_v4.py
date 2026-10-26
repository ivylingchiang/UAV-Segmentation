from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.data.dataset import MixedDataset, UAVDataset, UAVPseudoDataset
from src.data.fda import fda_transfer, low_freq_amplitude
from src.data.sampler import CurriculumSampler, interp
from src.data.transforms import build_transforms
from src.engine.pseudo import class_thresholds
from src.engine.train import check_init_compat

ROOT = Path(__file__).resolve().parents[1]


def _img(seed=0, h=60, w=80):
    return np.random.default_rng(seed).random((h, w, 3)).astype(np.float32)


def test_fda_identity_and_shape():
    src, donor = _img(0), _img(1)
    amp = low_freq_amplitude(donor, 0.1)
    assert np.allclose(fda_transfer(src, amp, 0.0), src)
    out = fda_transfer(src, amp, 0.1)
    assert out.shape == src.shape and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1
    assert not np.allclose(out, src)


def test_fda_moves_mean_color_toward_donor():
    src = _img(0) * 0.5                       # dark
    donor = 0.5 + _img(1) * 0.5               # bright
    out = fda_transfer(src, low_freq_amplitude(donor, 0.1), 0.1)
    assert abs(out.mean() - donor.mean()) < abs(src.mean() - donor.mean())


def test_interp():
    s = [[0, 0.0], [2, 0.1], [10, 0.3]]
    assert interp(s, 0) == 0 and interp(s, 1) == pytest.approx(0.05) and interp(s, 6) == pytest.approx(0.2)
    assert interp(s, 20) == pytest.approx(0.3) and interp(None, 5) == 0 and interp(0.4, 5) == 0.4


def test_curriculum_sampler_share_and_difficulty():
    share = [[0, 0.0], [1, 0.0], [2, 0.5]]
    diff = [[0, 0.2], [1, 0.2], [2, 1.0]]
    s = CurriculumSampler(n_train=4000, n_pseudo=100, share=share, difficulty=diff, seed=0)
    s.set_epoch(1)
    keys = list(s)
    assert len(keys) == 4000 and all(k[0] == "train" for k in keys)       # share 0 in epoch 1
    assert sorted(k[1] for k in keys) == list(range(4000))                  # a full permutation
    s.set_epoch(2)
    keys = list(s)
    pseudo = [k for k in keys if k[0] == "pseudo"]
    assert 0.2 < len(pseudo) / len(keys) < 0.3                              # share ramps 0 -> 0.5
    early = [k[1] for k in pseudo if k[2] < 1.2]
    assert early and max(early) < 40                                        # only the mildest images early on
    assert len(list(s)) == 4000 and keys == list(s)                         # deterministic per epoch


def test_class_thresholds():
    pred = [np.zeros((10, 10), np.uint8)]
    conf = [np.tile(np.arange(1, 101, dtype=np.uint8) * 2, 1).reshape(10, 10)]   # 2..200
    tau = class_thresholds(pred, conf, 50, 0.1)
    assert tau[0] == pytest.approx(100 / 255, abs=0.01)                     # median of 2..200
    assert tau[1] == 0.1                                                    # unseen class -> min_conf
    conf[0][:] = 0                                                          # removed pixels are excluded
    assert class_thresholds(pred, conf, 50, 0.1)[0] == 0.1


def test_init_compat_check():
    cfg = load_config(str(ROOT / "configs/v4/f0_finetune.yaml"))
    ok = {"cfg": {"data": {"split_seed": 42, "n_folds": 5, "group_size": 50}}}
    check_init_compat(ok, cfg, 0, "assets/e08a_fold0_best.pt")
    with pytest.raises(ValueError):
        check_init_compat(ok, cfg, 1, "assets/e08a_fold0_best.pt")          # wrong fold
    with pytest.raises(ValueError):
        check_init_compat({**ok, "fold": 2}, cfg, 0, "x.pt")                # stored fold wins
    bad = {"cfg": {"data": {"split_seed": 7, "n_folds": 5, "group_size": 50}}}
    with pytest.raises(ValueError):
        check_init_compat(bad, cfg, 0, "fold0/best.pt")                     # different split


def test_mixed_dataset_and_pseudo_items(tmp_path):
    rng = np.random.default_rng(0)
    for sub in ("train/imgs", "train/masks", "test/imgs", "pseudo"):
        (tmp_path / sub).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "train/imgs/0.png"), rng.integers(0, 255, (64, 80, 3), dtype=np.uint8))
    cv2.imwrite(str(tmp_path / "train/masks/0.png"), rng.integers(0, 16, (64, 80), dtype=np.uint8))
    cv2.imwrite(str(tmp_path / "test/imgs/4900.png"), rng.integers(0, 255, (64, 80, 3), dtype=np.uint8))
    lab = rng.integers(0, 16, (64, 80), dtype=np.uint8)
    lab[:10] = 255
    cv2.imwrite(str(tmp_path / "pseudo/4900.png"), lab)
    cfg = load_config(str(ROOT / "configs/v4/e42_pseudo.yaml"), ["input.train_crop=[32, 48]"])
    seen = []
    weather = lambda image, mask, index, t=None: (seen.append(t) or image, False)  # noqa: E731
    train = UAVDataset(str(tmp_path), [0], build_transforms(cfg, "val"), weather=weather)
    pseudo = UAVPseudoDataset(str(tmp_path), str(tmp_path / "pseudo"), [4900], build_transforms(cfg, "val"))
    mixed = MixedDataset(train, pseudo)
    a, b = mixed[("train", 0, 3.5)], mixed[("pseudo", 0, 3.5)]
    assert seen == [3.5] and not a["pseudo"] and b["pseudo"]
    assert set(a) == set(b)                                                 # same keys -> default collate works
    assert (b["mask"][:10] == 255).all()
