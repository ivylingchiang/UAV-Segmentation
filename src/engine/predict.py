"""Test-set inference at native resolution (800x600, padded to 608 internally)."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import H, W
from src.data.dataset import UAVTestDataset
from src.data.transforms import build_transforms
from src.engine.common import autocast, get_device, load_inference_model
from src.models.factory import build_model, forward_tta
from src.postprocess.presence import apply_filter, load_thresholds
from src.utils.logger import get_logger


@torch.no_grad()
def predict(cfg, ckpt: str, out_dir: str, save_probs: bool = False, presence: str | None = None) -> Path:
    """Write one uint8 label PNG per test image (values 0-15).

    presence: JSON with presence-filter thresholds (falls back to cfg.postprocess.presence_thresholds).
    save_probs stores fp16 softmax maps for ensembling; 1000 full-resolution 16-class maps take
    about 15 GB, so it is off by default.
    """
    # 1. load the EMA weights of the checkpoint, the presence thresholds and the 1000 test images
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger()
    device = get_device()
    model = load_inference_model(build_model(cfg), ckpt, device)
    thresholds = load_thresholds(presence or cfg.postprocess.get("presence_thresholds"))
    ds = UAVTestDataset(cfg.data.root, build_transforms(cfg, "test"), cache_dir=cfg.data.get("cache_dir"))
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.data.num_workers)
    n_changed = 0
    for batch in loader:
        # 2. forward pass at native resolution (padding only) with optional TTA, then argmax
        images = batch["image"].to(device)
        with autocast(device, cfg.train.amp):
            res = forward_tta(model, images, cfg.input.pad_multiple, cfg.eval.get("tta"))
        logits = res["logits"].float()
        preds = logits.argmax(1).cpu().numpy().astype(np.uint8)
        # 3. presence filter: remove predicted classes whose area or mean probability is below
        #    their threshold and reassign those pixels to the next most likely class
        if thresholds is not None:
            logits_np = logits.cpu().numpy()
            pres = res["presence"].float().cpu().numpy() if res["presence"] is not None else None
            for k in range(len(preds)):
                filtered = apply_filter(logits_np[k], thresholds, None if pres is None else pres[k]).astype(np.uint8)
                n_changed += int((filtered != preds[k]).any())
                preds[k] = filtered
        # 4. one 800x600 uint8 PNG per test image, same file name as the input (4000.png ... 4999.png);
        #    `main.py submit` turns this folder into the Kaggle file
        for k, name in enumerate(batch["name"]):
            assert preds[k].shape == (H, W), preds[k].shape
            cv2.imwrite(str(out / name), preds[k])
            if save_probs:
                np.save(out / name.replace(".png", ".npy"), logits[k].softmax(0).cpu().numpy().astype(np.float16))
    note = f"; presence filter changed {n_changed} images" if thresholds is not None else ""
    log.info(f"Wrote {len(ds)} masks to {out}{note}")
    return out


@torch.no_grad()
def predict_ensemble(cfg, ckpts: list[str], out_dir: str, presence: str | None = None,
                     weights: list[float] | None = None) -> Path:
    """Average the softmax probabilities of several checkpoints (e.g. the 5 fold models of one
    config), then apply the presence filter to the averaged map and write label PNGs.

    The filter works on logits; log(mean probability) is used so that softmax recovers the
    averaged probabilities exactly. Thresholds fitted for a single model are reused as they are.
    A checkpoint given as "config.yaml:best.pt" is built from that config (v5: mixing
    architectures); plain paths use `cfg`. weights: one per checkpoint (v6), normalized here;
    equal by default.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger()
    device = get_device()
    if weights is not None and len(weights) != len(ckpts):
        raise ValueError(f"{len(weights)} weights for {len(ckpts)} checkpoints")
    weights = [1.0] * len(ckpts) if weights is None else weights
    from src.config import load_config
    # 1. build every member with its own config (architecture, input scale, precision)
    models = []
    for c in ckpts:
        mcfg = cfg
        if ".yaml:" in c:
            path, c = c.split(":", 1)
            mcfg = load_config(path)
        models.append((mcfg, load_inference_model(build_model(mcfg), c, device)))
    thresholds = load_thresholds(presence or cfg.postprocess.get("presence_thresholds"))
    ds = UAVTestDataset(cfg.data.root, build_transforms(cfg, "test"), cache_dir=cfg.data.get("cache_dir"))
    loader = DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.data.num_workers)
    n_changed = 0
    for batch in loader:
        # 2. weighted average of the members' softmax maps (each with its own TTA and input scale)
        images = batch["image"].to(device)
        prob_sum = None
        for (mcfg, m), w in zip(models, weights):
            with autocast(device, mcfg.train.amp):
                logits = forward_tta(m, images, mcfg.input.pad_multiple, cfg.eval.get("tta"))["logits"]
            p = logits.float().softmax(1) * w
            prob_sum = p if prob_sum is None else prob_sum + p
        log_probs = (prob_sum / sum(weights)).clamp_min(1e-8).log().cpu().numpy()
        # 3. argmax of the averaged map, presence filter, and one label PNG per test image
        for k, name in enumerate(batch["name"]):
            pred = log_probs[k].argmax(0).astype(np.uint8)
            if thresholds is not None:
                filtered = apply_filter(log_probs[k], thresholds).astype(np.uint8)
                n_changed += int((filtered != pred).any())
                pred = filtered
            assert pred.shape == (H, W), pred.shape
            cv2.imwrite(str(out / name), pred)
    note = f"; presence filter changed {n_changed} images" if thresholds is not None else ""
    log.info(f"Ensemble of {len(models)} models: wrote {len(ds)} masks to {out}{note}")
    return out
