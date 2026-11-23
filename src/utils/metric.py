"""Official Kaggle metric and evaluation bookkeeping.

Kaggle score: for every image, IoU of each of the 16 classes (counted as 1.0 when the class
is absent from both prediction and ground truth), averaged over classes and images.
"""
import numpy as np

from src.constants import NUM_CLASSES, weather_of


def confusion_matrix(pred: np.ndarray, gt: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Shape (num_classes, num_classes + 1). Rows: ground truth; columns: prediction, where the
    last column collects predictions outside [0, num_classes) (they belong to no class).
    Pixels with gt outside [0, num_classes) are ignored."""
    valid = gt < num_classes
    p = pred[valid].astype(np.int64)
    p = np.where((p >= 0) & (p < num_classes), p, num_classes)
    idx = gt[valid].astype(np.int64) * (num_classes + 1) + p
    return np.bincount(idx, minlength=num_classes * (num_classes + 1)).reshape(num_classes, num_classes + 1)


def per_image_iou(conf: np.ndarray) -> np.ndarray:
    """Per-class IoU of one image from its (C, C+1) confusion matrix, with empty-vs-empty = 1."""
    c = conf.shape[0]
    inter = np.diag(conf[:, :c]).astype(np.float64)
    union = conf[:, :c].sum(0) + conf.sum(1) - inter          # predicted + ground-truth - overlap
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def official_score(pred: np.ndarray, gt: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    """Official score of a single image: mean of the 16 per-class IoUs."""
    return float(per_image_iou(confusion_matrix(pred, gt, num_classes)).mean())


class SegMetric:
    """Accumulates the official per-image score and a dataset-level confusion matrix."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.conf = np.zeros((self.num_classes, self.num_classes + 1), np.int64)
        self.image_ious = []          # one (num_classes,) array per image
        self.indices = []
        self.presence = []            # (n_gt_classes, false-positive classes, missed classes) per image

    def update(self, pred: np.ndarray, gt: np.ndarray, index: int) -> None:
        """Add one image: its per-class IoU and its presence errors (spurious / missed classes)."""
        conf = confusion_matrix(pred, gt, self.num_classes)
        self.conf += conf
        self.image_ious.append(per_image_iou(conf))
        self.indices.append(index)
        gt_present = conf.sum(1) > 0
        pred_present = conf[:, :self.num_classes].sum(0) > 0
        self.presence.append((int(gt_present.sum()), int((pred_present & ~gt_present).sum()),
                              int((gt_present & ~pred_present).sum())))

    def presence_errors(self) -> tuple[float, float]:
        """Mean number of (false-positive, missed) classes per image."""
        p = np.array(self.presence)
        return float(p[:, 1].mean()), float(p[:, 2].mean())

    def sparse_official(self, max_classes: int = 5) -> float:
        """Official score restricted to images with at most `max_classes` GT classes (Sparse-Val)."""
        p = np.array(self.presence)
        sel = p[:, 0] <= max_classes
        return float(self.per_image()[sel].mean()) if sel.any() else float("nan")

    def per_class_iou(self) -> np.ndarray:
        """Per-image IoU averaged per class; its mean equals official()."""
        return np.mean(self.image_ious, axis=0)

    def official(self) -> float:
        """The Kaggle score: mean over images and classes of the per-image IoU."""
        return float(self.per_class_iou().mean())

    def per_image(self) -> np.ndarray:
        return np.array([iou.mean() for iou in self.image_ious])

    def by_weather(self) -> dict[str, float]:
        """Official score per weather block (Normal / Rain / Snow / Fallen, from the image index)."""
        scores = self.per_image()
        groups = {}
        for idx, s in zip(self.indices, scores):
            groups.setdefault(weather_of(idx), []).append(s)
        return {k: float(np.mean(v)) for k, v in groups.items()}

    def dataset_miou(self) -> float:
        """Diagnostic only: IoU from the accumulated confusion matrix, classes absent everywhere skipped."""
        c = self.num_classes
        inter = np.diag(self.conf[:, :c]).astype(np.float64)
        union = self.conf[:, :c].sum(0) + self.conf.sum(1) - inter
        present = union > 0
        return float((inter[present] / union[present]).mean())

    def confusion(self, normalize: bool = True) -> np.ndarray:
        """(C, C) matrix; rows are normalized by all ground-truth pixels of the class."""
        square = self.conf[:, :self.num_classes]
        if not normalize:
            return square.copy()
        rows = self.conf.sum(1, keepdims=True)
        return square / np.maximum(rows, 1)
