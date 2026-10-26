import numpy as np
import pytest

from src.utils.metric import SegMetric, official_score


def _label(seed=0, n_classes=10):
    return np.random.default_rng(seed).integers(0, n_classes, (60, 80)).astype(np.uint8)


def test_perfect_prediction():
    gt = _label()
    assert official_score(gt, gt) == 1.0


def test_one_pixel_of_absent_class():
    gt = _label(n_classes=10)               # classes 10-15 absent
    pred = gt.copy()
    pred[0, 0] = 15
    score = official_score(pred, gt)
    assert score < 15 / 16                  # class 15: 1 -> 0; the original class also loses a pixel
    assert score > 15 / 16 - 0.01


def test_all_wrong():
    gt = np.zeros((60, 80), np.uint8)
    pred = np.ones((60, 80), np.uint8)
    # classes 0 and 1 get IoU 0, the other 14 classes are empty-vs-empty
    assert official_score(pred, gt) == pytest.approx(14 / 16)


def test_segmetric_consistency():
    m = SegMetric()
    for k in range(4):                      # one image per weather block
        gt = _label(k)
        pred = gt.copy()
        pred[: 10 * k] = 3
        m.update(pred, gt, index=k * 1000)
    assert m.per_class_iou().mean() == pytest.approx(m.official())
    assert m.official() == pytest.approx(m.per_image().mean())
    assert set(m.by_weather()) == {"Normal", "Rain", "Snow", "Fallen"}


def test_out_of_range_prediction_counts_as_miss():
    gt = np.zeros((10, 10), np.uint8)
    pred = gt.copy()
    pred[0, :5] = 255                       # 5 pixels predicted as "no class"
    # class 0: inter 95, union 100 -> 0.95; other 15 classes empty -> 1
    assert official_score(pred, gt) == pytest.approx((0.95 + 15) / 16)
