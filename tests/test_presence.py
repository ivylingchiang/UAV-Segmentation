import numpy as np

from src.postprocess.presence import apply_filter, fit_thresholds, image_stats, stack_stats


def _logits(label: np.ndarray, c: int = 16, margin: float = 4.0) -> np.ndarray:
    """Logits whose argmax is `label`, with class 0 as the clear second choice everywhere."""
    lg = np.zeros((c, *label.shape), np.float32)
    lg[0] = 1.0
    for k in np.unique(label):
        lg[k][label == k] = margin
    return lg


def test_zero_thresholds_do_not_change_prediction():
    label = np.random.default_rng(0).integers(0, 5, (30, 40))
    lg = _logits(label)
    th = {k: {"area": 0, "prob": 0.0, "presence": 0.0} for k in range(16)}
    assert np.array_equal(apply_filter(lg, th), lg.argmax(0))


def test_small_class_removed_and_reassigned_to_second_best():
    label = np.zeros((30, 40), int)
    label[:10] = 2            # 400 px of class 2
    label[0, 0] = 7           # a single pixel of class 7
    lg = _logits(label)
    th = {k: {"area": 5, "prob": 0.0, "presence": 0.0} for k in range(16)}
    out = apply_filter(lg, th)
    assert (out != 7).all()             # class 7 removed entirely
    assert out[0, 0] == 0               # reassigned to the second most probable class
    assert (out[label == 2] == 2).all()  # large class untouched


def test_small_regions_of_kept_class_survive():
    label = np.zeros((30, 40), int)
    label[:10] = 3
    label[20, 20] = 3         # isolated 1-px region of a class that is kept overall
    lg = _logits(label)
    th = {k: {"area": 50, "prob": 0.0, "presence": 0.0} for k in range(16)}
    assert apply_filter(lg, th)[20, 20] == 3


def test_fit_prefers_removing_spurious_classes():
    items = []
    for i in range(40):
        gt = np.zeros((20, 20), int)
        gt[:10] = 1
        pred = gt.copy()
        if i % 2:
            pred[0, 0] = 9    # spurious 1-px prediction of class 9, which is absent from GT
        items.append(image_stats(_logits(pred), gt))
    th = fit_thresholds(stack_stats(items))
    assert th[9]["area"] > 1 or th[9]["prob"] > 0       # class 9 gets a removing rule
    assert th[1] == {"area": 0, "prob": 0.0, "presence": 0.0}   # class 1 is always right: keep it
