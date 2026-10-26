"""Out-of-fold statistics and presence-threshold fitting (E41).

Training runs write oof_stats.npz automatically (engine/train.py: finalize); dump_oof does the
same for an existing checkpoint, e.g. the E01 fold-0 model trained before this module existed.
"""
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.constants import CLASS_NAMES, NUM_CLASSES
from src.data.dataset import UAVDataset
from src.data.split import get_fold
from src.data.transforms import build_transforms
from src.engine.common import get_device, load_inference_model
from src.engine.evaluate import evaluate
from src.models.factory import build_model
from src.postprocess.presence import (approx_iou, drop_mask, fit_thresholds, load_thresholds,
                                      save_thresholds)
from src.utils.logger import get_logger


def _val_loader(cfg, fold: int) -> DataLoader:
    _, val_ids = get_fold(cfg, fold)
    ds = UAVDataset(cfg.data.root, val_ids, build_transforms(cfg, "val"), cache_dir=cfg.data.get("cache_dir"))
    return DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.data.num_workers)


def dump_oof(cfg, ckpt: str, fold: int, out_path: str) -> Path:
    model = load_inference_model(build_model(cfg), ckpt, get_device())
    res = evaluate(model, _val_loader(cfg, fold), get_device(), cfg, collect_stats=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, fold=fold, **res.stats)
    get_logger().info(f"OOF stats for fold {fold}: {len(res.stats['index'])} images, "
                      f"official {res.metric.official():.4f} -> {out_path}")
    return Path(out_path)


def load_oof(paths: list[str]) -> dict:
    parts = [dict(np.load(p)) for p in paths]
    keys = [k for k in parts[0] if k != "fold"]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def tune_presence(oof_paths: list[str], out_json: str, check_cfg=None, check_ckpt: str | None = None,
                  check_fold: int = 0) -> dict:
    """Fit per-class thresholds on the given OOF files, report the approximate OOF gain, and,
    if a checkpoint is given, evaluate exactly on `check_fold` (which must not be in oof_paths)."""
    log = get_logger()
    stats = load_oof(oof_paths)
    th = fit_thresholds(stats)
    raw = stats["iou_raw"].mean()
    fitted = approx_iou(stats, drop_mask(stats, th)).mean()
    meta = {"oof_files": [str(p) for p in oof_paths], "n_images": int(len(stats["index"])),
            "oof_raw": float(raw), "oof_filtered_approx": float(fitted)}
    log.info(f"OOF ({meta['n_images']} images): raw {raw:.4f} -> filtered (approx.) {fitted:.4f}")
    for k in range(NUM_CLASSES):
        log.info(f"  {k:2d} {CLASS_NAMES[k]:12s} {th[k]}")
    if check_cfg is not None and check_ckpt:
        model = load_inference_model(build_model(check_cfg), check_ckpt, get_device())
        res = evaluate(model, _val_loader(check_cfg, check_fold), get_device(), check_cfg, thresholds=th)
        meta.update({"check_fold": check_fold, "check_raw": res.metric.official(),
                     "check_filtered": res.metric_pp.official(),
                     "check_fp_per_img": res.metric_pp.presence_errors()[0],
                     "check_fn_per_img": res.metric_pp.presence_errors()[1]})
        log.info(f"fold {check_fold} exact: raw {meta['check_raw']:.4f} -> filtered {meta['check_filtered']:.4f} "
                 f"(fp/img {meta['check_fp_per_img']:.2f}, fn/img {meta['check_fn_per_img']:.2f})")
    save_thresholds(th, out_json, meta)
    return meta


def check_thresholds(cfg, ckpt: str, thresholds_json: str, fold: int = 0) -> dict:
    th = load_thresholds(thresholds_json)
    model = load_inference_model(build_model(cfg), ckpt, get_device())
    res = evaluate(model, _val_loader(cfg, fold), get_device(), cfg, thresholds=th)
    return {"raw": res.metric.official(), "filtered": res.metric_pp.official()}
