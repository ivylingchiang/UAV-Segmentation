"""Class-level presence filtering (E41).

Under the official metric a single pixel of a class that is absent from an image turns that
class's IoU from 1 into 0, and E01 predicts 1.28 such classes per image. The filter decides,
per image and per class, whether to keep the class or remove it entirely; removed pixels go to
the next most probable class. Small regions of kept classes are never deleted, because 87-98 %
of the ground-truth components are smaller than 50 pixels (dev/01_dataset.md §6).

A class c is removed from an image when it is predicted and
    pred_area < area_c  or  mean_prob < prob_c  or  presence_prob < presence_c.
Thresholds are fitted per class on out-of-fold statistics and checked exactly on fold 0.
"""
import itertools
import json
from pathlib import Path

import numpy as np

from src.constants import NUM_CLASSES
from src.utils.metric import confusion_matrix, per_image_iou

GRID = {
    "area": [0, 25, 50, 100, 200, 400, 800, 1600],
    "prob": [0.0, 0.4, 0.5, 0.6, 0.7],
    "presence": [0.0, 0.1, 0.2, 0.3, 0.5],
}
STAT_KEYS = ["pred_area", "mean_prob", "presence_prob", "gt_present", "iou_raw"]


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the class axis (axis 0)."""
    z = logits - logits.max(0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(0, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def image_stats(logits: np.ndarray, gt: np.ndarray | None = None,
                presence_logits: np.ndarray | None = None) -> dict:
    """Per-class statistics of one image. logits: C x H x W (float32)."""
    c = logits.shape[0]
    pred = logits.argmax(0)
    probs = softmax(logits)
    # predicted area of every class, and the mean probability over the pixels assigned to it
    area = np.bincount(pred.ravel(), minlength=c).astype(np.int64)
    mean_prob = np.zeros(c, np.float32)
    for k in np.nonzero(area)[0]:
        mean_prob[k] = probs[k][pred == k].mean()
    stats = {
        "pred_area": area,
        "mean_prob": mean_prob,
        "presence_prob": sigmoid(presence_logits).astype(np.float32) if presence_logits is not None
        else np.full(c, np.nan, np.float32),
    }
    # with ground truth (out-of-fold predictions): whether the class is really present, and its raw IoU
    if gt is not None:
        stats["gt_present"] = np.bincount(gt[gt < c].ravel(), minlength=c) > 0
        stats["iou_raw"] = per_image_iou(confusion_matrix(pred, gt, c))
    return stats


def stack_stats(items: list[dict]) -> dict:
    """List of per-image dicts -> dict of N x C arrays."""
    return {k: np.stack([s[k] for s in items]) for k in items[0]}


def drop_mask(stats: dict, th: dict) -> np.ndarray:
    """N x C boolean: which predicted classes are removed by thresholds `th` (per-class dicts)."""
    n, c = stats["pred_area"].shape
    drop = np.zeros((n, c), bool)
    for k in range(c):
        t = th.get(k, {"area": 0, "prob": 0.0, "presence": 0.0})      # missing class: never removed
        d = stats["pred_area"][:, k] < t["area"]
        d |= stats["mean_prob"][:, k] < t["prob"]
        pp = stats["presence_prob"][:, k]
        d |= np.where(np.isnan(pp), False, pp < t["presence"])         # NaN: model without presence head
        drop[:, k] = d & (stats["pred_area"][:, k] > 0)
    return drop


def approx_iou(stats: dict, drop: np.ndarray) -> np.ndarray:
    """N x C IoU after removal, ignoring the small effect of reassigned pixels on other classes:
    a removed absent class scores 1, a removed present class scores 0."""
    removed = np.where(stats["gt_present"], 0.0, 1.0)
    return np.where(drop, removed, stats["iou_raw"])


def fit_thresholds(stats: dict, grid: dict = GRID) -> dict[int, dict]:
    """Independently for every class, pick the grid point that maximizes its mean OOF IoU.
    Ties prefer the least aggressive thresholds (grid order)."""
    has_presence = not np.isnan(stats["presence_prob"]).all()
    presence_grid = grid["presence"] if has_presence else [0.0]
    n, c = stats["pred_area"].shape
    best = {}
    for k in range(c):
        # classes are scored independently under the metric, so each class gets its own grid search
        sub = {key: stats[key][:, k:k + 1] for key in STAT_KEYS}
        top = (-1.0, None)
        for a, p, q in itertools.product(grid["area"], grid["prob"], presence_grid):
            th = {0: {"area": a, "prob": p, "presence": q}}
            score = approx_iou(sub, drop_mask(sub, th)).mean()
            if score > top[0] + 1e-12:
                top = (score, {"area": a, "prob": p, "presence": q})
        best[k] = top[1]
    return best


def apply_filter(logits: np.ndarray, thresholds: dict, presence_logits: np.ndarray | None = None) -> np.ndarray:
    """Return the filtered label map (H x W) for one image."""
    # 1. decide which predicted classes to remove from this image
    stats = image_stats(logits, presence_logits=presence_logits)
    one = {k: v[None] for k, v in stats.items()}
    drop = drop_mask(one, thresholds)[0]
    if not drop.any():
        return logits.argmax(0)
    # 2. remove them entirely: their logits become -inf, so their pixels take the next most likely class
    masked = logits.copy()
    masked[drop] = -np.inf
    return masked.argmax(0)


def save_thresholds(th: dict, path: str, meta: dict | None = None) -> None:
    """Write {class: {area, prob, presence}} plus metadata (source OOF files, scores) as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "thresholds": {str(k): v for k, v in th.items()}}
    Path(path).write_text(json.dumps(payload, indent=1))


def load_thresholds(path: str | None) -> dict | None:
    """Read a thresholds JSON written by save_thresholds; None if no path is given (no filtering)."""
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    return {int(k): v for k, v in data["thresholds"].items()}
