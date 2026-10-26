"""Pseudo-labels for the degraded test images (v4, E42; dev/e04_implementation.md §5.4).

Teacher: mean softmax of the given checkpoints (+ cfg.eval.tta). For local experiments only the
fold-0 model is used, so the fold-0 validation stays leak-free (§16.2).
Per pixel: label = argmax, confidence = max probability. Pixels are set to 255 (ignored) when
  - their class is removed by the presence filter (the teacher's likely false positives), or
  - their confidence is below the class threshold tau_c = max(min_conf, percentile of the
    confidences of all pixels predicted as c) (class-balanced, as in CBST, arXiv:1810.07911).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import CLASS_NAMES, NUM_CLASSES
from src.data.dataset import UAVTestDataset
from src.data.degradation import load_degraded
from src.data.transforms import build_transforms
from src.engine.common import autocast, get_device, load_inference_model
from src.models.factory import build_model, forward_tta
from src.postprocess.presence import apply_filter, load_thresholds
from src.utils.logger import get_logger

IGNORE = 255


def class_thresholds(preds: list[np.ndarray], confs: list[np.ndarray], percentile: float, min_conf: float) -> np.ndarray:
    """tau_c from per-class histograms of uint8 confidences (0 = removed pixel, excluded)."""
    hist = np.zeros((NUM_CLASSES, 256), np.int64)
    for p, c in zip(preds, confs):
        keep = c > 0
        np.add.at(hist, (p[keep], c[keep]), 1)
    tau = np.full(NUM_CLASSES, min_conf)
    for k in range(NUM_CLASSES):
        total = hist[k].sum()
        if total:
            q = int(np.searchsorted(np.cumsum(hist[k]), percentile / 100 * total))
            tau[k] = max(min_conf, q / 255)
    return tau


@torch.no_grad()
def make_pseudo_labels(cfg, ckpts: list[str], ids_json: str, out_dir: str, presence: str | None = None,
                       percentile: float = 50.0, min_conf: float = 0.6) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger()
    device = get_device()
    models = [load_inference_model(build_model(cfg), c, device) for c in ckpts]
    thresholds = load_thresholds(presence)
    ids = load_degraded(ids_json)["ids"]
    ds = UAVTestDataset(cfg.data.root, build_transforms(cfg, "test"), ids=ids, cache_dir=cfg.data.get("cache_dir"))
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.data.num_workers)
    preds, confs, names = [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        prob = 0
        for m in models:
            with autocast(device, cfg.train.amp):
                logits = forward_tta(m, images, cfg.input.pad_multiple, cfg.eval.get("tta"))["logits"]
            prob = prob + logits.float().softmax(1)
        prob = prob / len(models)
        conf, pred = prob.max(1)
        log_prob = prob.clamp_min(1e-8).log().cpu().numpy()
        pred, conf = pred.cpu().numpy().astype(np.uint8), (conf.cpu().numpy() * 255).round().astype(np.uint8)
        for k, name in enumerate(batch["name"]):
            c = np.maximum(conf[k], 1)                  # 0 is reserved for removed pixels
            if thresholds is not None:
                removed = apply_filter(log_prob[k], thresholds).astype(np.uint8) != pred[k]
                c[removed] = 0
            preds.append(pred[k])
            confs.append(c)
            names.append(name)
    tau = class_thresholds(preds, confs, percentile, min_conf)
    kept_frac, class_pixels = [], np.zeros(NUM_CLASSES, np.int64)
    for p, c, name in zip(preds, confs, names):
        label = p.copy()
        label[(c == 0) | (c < np.round(tau[p] * 255))] = IGNORE
        cv2.imwrite(str(out / name), label)
        kept = label != IGNORE
        kept_frac.append(float(kept.mean()))
        class_pixels += np.bincount(label[kept], minlength=NUM_CLASSES)[:NUM_CLASSES]
    summary = {
        "teacher": ckpts, "tta": cfg.eval.get("tta"), "presence": presence, "ids": ids_json,
        "percentile": percentile, "min_conf": min_conf, "n_images": len(names),
        "tau": {CLASS_NAMES[k]: round(float(tau[k]), 4) for k in range(NUM_CLASSES)},
        "kept_fraction_mean": round(float(np.mean(kept_frac)), 4),
        "kept_fraction": {n: round(f, 4) for n, f in zip(names, kept_frac)},
        "class_pixels": {CLASS_NAMES[k]: int(class_pixels[k]) for k in range(NUM_CLASSES)},
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    log.info(f"Pseudo-labels for {len(names)} images in {out}; mean kept fraction {summary['kept_fraction_mean']:.3f}")
    return summary
