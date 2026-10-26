"""Evaluate single models and softmax-averaged ensembles on one validation fold (v5).

All members must have been trained without that fold (e.g. fold-0 models of different
architectures), so the ensemble score is leak-free. Members may use different configs.

Usage:
    python src/analysis/ensemble_eval.py --fold 0 --tta hflip --presence configs/presence/v4_f0_tta.json \
        --member E08a=configs/e08a_effb4_lovasz.yaml:<ckpt> --member E12a=configs/v5/e12a_unet_convnext_tiny.yaml:<ckpt> \
        --combo E08a+E12a --out outputs/ensemble/fold0.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.constants import CLASS_NAMES
from src.engine.common import autocast, get_device, load_inference_model
from src.engine.train import build_loaders
from src.models.factory import build_model, forward_tta
from src.postprocess.presence import apply_filter, load_thresholds
from src.utils.metric import SegMetric


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", action="append", required=True, help="NAME=config.yaml:best.pt")
    ap.add_argument("--combo", action="append", default=[], help="NAME1+NAME2[+...]; default: all subsets")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tta", nargs="*", default=None)
    ap.add_argument("--presence", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = get_device()
    members = {}
    for spec in args.member:
        name, rest = spec.split("=", 1)
        cfg_path, ckpt = rest.split(":", 1)
        cfg = load_config(cfg_path, ["data.num_workers=0"])
        members[name] = (cfg, load_inference_model(build_model(cfg), ckpt, device))
    names = list(members)
    combos = [c.split("+") for c in args.combo] or [list(s) for r in range(1, len(names) + 1)
                                                   for s in itertools.combinations(names, r)]
    thresholds = load_thresholds(args.presence)
    cfg0 = members[names[0]][0]
    _, loader = build_loaders(cfg0, args.fold, debug=False)
    metrics = {"+".join(c): (SegMetric(), SegMetric()) for c in combos}
    for batch in loader:
        images = batch["image"].to(device)
        probs = {}
        for name, (cfg, model) in members.items():
            with autocast(device, cfg.train.amp):
                logits = forward_tta(model, images, cfg.input.pad_multiple, args.tta)["logits"]
            probs[name] = logits.float().softmax(1)
        gts = batch["mask"].numpy()
        for combo in combos:
            p = sum(probs[n] for n in combo) / len(combo)
            logp = p.clamp_min(1e-8).log().cpu().numpy()
            pred = logp.argmax(1)
            raw, pp = metrics["+".join(combo)]
            for k, idx in enumerate(batch["index"].tolist()):
                raw.update(pred[k], gts[k], idx)
                if thresholds is not None:
                    pp.update(apply_filter(logp[k], thresholds), gts[k], idx)
    out = {}
    for key, (raw, pp) in metrics.items():
        fp, fn = raw.presence_errors()
        out[key] = {"raw": raw.official(), "filtered": pp.official() if thresholds is not None else None,
                    "fp_per_img": fp, "fn_per_img": fn,
                    "iou": {CLASS_NAMES[c]: float(v) for c, v in enumerate(raw.per_class_iou())}}
        f = f"{out[key]['filtered']:.4f}" if thresholds is not None else "-"
        print(f"{key:28s} raw {out[key]['raw']:.4f} filtered {f} fp/img {fp:.2f} fn/img {fn:.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"fold": args.fold, "tta": args.tta, "presence": args.presence,
                                          "results": out}, indent=1))


if __name__ == "__main__":
    main()
