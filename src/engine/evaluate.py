"""Validation with the official per-image metric."""
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.constants import CLASS_NAMES, weather_of
from src.engine.common import autocast
from src.losses.seg_losses import IGNORE_INDEX
from src.models.factory import forward_tta
from src.postprocess.presence import apply_filter, image_stats, stack_stats
from src.utils.metric import SegMetric


@dataclass
class EvalResult:
    metric: SegMetric                       # raw argmax predictions
    loss: float                             # mean cross-entropy
    metric_pp: SegMetric | None = None      # after presence filtering (if thresholds were given)
    samples: dict = field(default_factory=dict)
    stats: dict | None = None               # per-image, per-class statistics (OOF)
    presence_auc: float | None = None       # presence head quality (if the model has one)


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based ROC AUC; NaN when only one class is present."""
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(1, len(scores) + 1)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


@torch.no_grad()
def evaluate(model, loader: DataLoader, device, cfg, keep_samples: int = 0,
             thresholds: dict | None = None, collect_stats: bool = False) -> EvalResult:
    """Run the model on full validation images.

    keep_samples: up to this many (index, image_tensor, gt, pred) tuples per weather for figures.
    thresholds: presence-filter thresholds; if given, metric_pp holds the filtered score.
    collect_stats: return per-image statistics for presence-threshold fitting (src/postprocess).
    """
    model.eval()
    metric, metric_pp = SegMetric(), (SegMetric() if thresholds is not None else None)
    loss_sum, n = 0.0, 0
    samples, stats, pres, pres_gt = {}, [], [], []
    need_logits = thresholds is not None or collect_stats
    for batch in loader:
        # 1. forward pass on the full image (reflect-padded to a multiple of 32, logits cropped back),
        #    with optional test-time augmentation
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        with autocast(device, cfg.train.amp):
            out = forward_tta(model, images, cfg.input.pad_multiple, cfg.eval.get("tta"))
        logits = out["logits"].float()
        # 2. validation loss (cross-entropy only) and the raw argmax prediction
        loss_sum += F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX).item() * len(images)
        n += len(images)
        preds = logits.argmax(1).cpu().numpy()
        gts = masks.cpu().numpy()
        logits_np = logits.cpu().numpy() if need_logits else None
        presence_np = out["presence"].float().cpu().numpy() if out["presence"] is not None else None
        # 3. per image: accumulate the official metric on the raw prediction, the filtered prediction
        #    (presence filter), per-class statistics for threshold fitting, and example images for figures
        for k, idx in enumerate(batch["index"].tolist()):
            metric.update(preds[k], gts[k], idx)
            p_k = presence_np[k] if presence_np is not None else None
            if presence_np is not None:
                pres.append(p_k)
                pres_gt.append(np.bincount(gts[k].ravel(), minlength=logits.shape[1])[:logits.shape[1]] > 0)
            if thresholds is not None:
                metric_pp.update(apply_filter(logits_np[k], thresholds, p_k), gts[k], idx)
            if collect_stats:
                s = image_stats(logits_np[k], gts[k], p_k)
                s["index"] = idx
                stats.append(s)
            if keep_samples:
                bucket = samples.setdefault(weather_of(idx), [])
                if len(bucket) < keep_samples:
                    bucket.append((idx, batch["image"][k], gts[k], preds[k]))
    # quality of the optional presence head (mean per-class ROC AUC); unused by the final models
    auc = None
    if pres:
        p, g = np.stack(pres), np.stack(pres_gt)
        auc = float(np.nanmean([binary_auc(p[:, c], g[:, c]) for c in range(p.shape[1])]))
    return EvalResult(metric, loss_sum / max(n, 1), metric_pp, samples,
                      stack_stats(stats) if stats else None, auc)


def summarize(res: EvalResult, sparse_max_classes: int = 5) -> dict:
    """Flat dict of metrics for metrics.csv / val_summary.json."""
    m = res.metric
    fp, fn = m.presence_errors()        # spurious / missed classes per image
    row = {"val_loss": res.loss, "val_official": m.official(), "val_dataset_miou": m.dataset_miou(),
           "val_fp_per_img": fp, "val_fn_per_img": fn,
           "val_official_sparse": m.sparse_official(sparse_max_classes)}
    if res.metric_pp is not None:
        row["val_official_pp"] = res.metric_pp.official()
    if res.presence_auc is not None:
        row["val_presence_auc"] = res.presence_auc
    for w, s in m.by_weather().items():
        row[f"val_official_{w}"] = s
    for c, v in enumerate(m.per_class_iou()):
        row[f"val_iou_c{c}"] = float(v)
    return row


def format_per_class(metric: SegMetric) -> str:
    """One log line with the per-class IoU, e.g. '0:sky/bg=0.951  1:tree-A=0.903 ...'."""
    return "  ".join(f"{c}:{CLASS_NAMES[c]}={v:.3f}" for c, v in enumerate(metric.per_class_iou()))
