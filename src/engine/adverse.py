"""Adverse-Val (dev/e03_implementation.md §5.3): the fold-0 validation images with synthetic
Fog / Dust at fixed seeds, plus a held-out synthesizer (Alt) that is never used in training.

The synthesis parameters always come from ADVERSE_CALIB, not from the model's config, so every
model is evaluated on exactly the same images.
"""
import csv
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.constants import CLASS_NAMES
from src.data.dataset import UAVDataset
from src.data.split import get_fold
from src.data.transforms import build_transforms
from src.data.weather import FixedWeather
from src.engine.common import get_device, load_inference_model
from src.engine.evaluate import evaluate
from src.models.factory import build_model
from src.postprocess.presence import load_thresholds
from src.utils.logger import get_logger

ADVERSE_CALIB = "configs/weather/calib.json"
DEFAULT_CONDITIONS = (["clean"] + [f"fog:{s}" for s in range(1, 6)] + [f"dust:{s}" for s in range(1, 6)]
                      + ["alt-fog:3", "alt-dust:3"])


def parse_condition(cond: str):
    """'clean' | 'fog:3' | 'dust:5' | 'alt-fog:3' -> FixedWeather or None."""
    if cond == "clean":
        return None
    name, _, sev = cond.partition(":")
    method, kind = ("alt", name[4:]) if name.startswith("alt-") else ("physics", name)
    if kind not in ("fog", "dust"):
        raise ValueError(cond)
    return FixedWeather(kind, float(sev or 3), method, ADVERSE_CALIB)


def adverse_val(cfg, ckpt: str, out_csv: str, presence: str | None = None, fold: int = 0,
                conditions=DEFAULT_CONDITIONS) -> list[dict]:
    log = get_logger()
    device = get_device()
    model = load_inference_model(build_model(cfg), ckpt, device)
    thresholds = load_thresholds(presence or cfg.postprocess.get("presence_thresholds"))
    _, val_ids = get_fold(cfg, fold)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cond in conditions:
        ds = UAVDataset(cfg.data.root, val_ids, build_transforms(cfg, "val"), cache_dir=cfg.data.get("cache_dir"),
                        weather=parse_condition(cond))
        loader = DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.data.num_workers)
        res = evaluate(model, loader, device, cfg, thresholds=thresholds)
        fp, fn = res.metric.presence_errors()
        row = {"condition": cond, "official": res.metric.official(),
               "official_filtered": res.metric_pp.official() if res.metric_pp is not None else float("nan"),
               "fp_per_img": fp, "fn_per_img": fn}
        if res.metric_pp is not None:
            row["fp_per_img_filtered"], row["fn_per_img_filtered"] = res.metric_pp.presence_errors()
        row.update({f"iou_{c}": float(v) for c, v in enumerate(res.metric.per_class_iou())})
        rows.append(row)
        np.save(out.with_name(f"{out.stem}_{cond.replace(':', 's')}_confusion.npy"),
                res.metric.confusion(normalize=False))
        log.info(f"[adverse] {cond:10s} official {row['official']:.4f} filtered {row['official_filtered']:.4f} "
                 f"fp/img {fp:.2f} fn/img {fn:.2f}")
        with open(out, "w", newline="") as f:          # rewritten after every condition
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    log.info("classes: " + ", ".join(f"{c}={n}" for c, n in enumerate(CLASS_NAMES)))
    return rows
