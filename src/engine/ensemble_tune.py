"""Fit the weights and presence thresholds of the cross-architecture ensemble on OOF predictions (v6).

Every fold has one model per architecture trained without that fold, so the weighted average of
the three models on fold k is out-of-fold. Full-resolution probabilities of 4000 images would take
about 76 GB per architecture at 8 bits, so `collect` keeps only the per-image statistics of every
weight candidate; `select` then works offline:
  - one (weights, thresholds) pair per held-out fold, fitted on the other four folds,
  - the final pair, fitted on all five folds (no leak-free estimate of its own),
and `exact` scores the held-out pairs with the real filter on the fold they did not see.

Runs on Kaggle through kaggle/run_experiment.py (ENSEMBLE mode), which calls the three steps with
    python -m src.engine.ensemble_tune collect|select|exact ...
v7 adds `arms`: fixed ensemble variants (other members, upscaled TTA) scored on one fold.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import load_config
from src.constants import NUM_CLASSES
from src.engine.common import autocast, get_device, load_inference_model
from src.engine.train import build_loaders
from src.models.factory import build_model, forward_tta
from src.postprocess.presence import (STAT_KEYS, apply_filter, approx_iou, drop_mask, fit_thresholds,
                                      load_thresholds, save_thresholds)
from src.utils.logger import get_logger
from src.utils.metric import SegMetric, confusion_matrix, per_image_iou

TTA = ["hflip"]


def weight_grid(n: int, steps: int = 10) -> np.ndarray:
    """All weight vectors of n members with entries in multiples of 1/steps, summing to 1."""
    return np.array([w for w in itertools.product(range(steps + 1), repeat=n) if sum(w) == steps]) / steps


def probs_stats(probs: torch.Tensor, gt: np.ndarray) -> dict:
    """The statistics of image_stats for one averaged probability map (C x H x W, on any device):
    area and mean top probability of every predicted class, GT presence and raw IoU."""
    top, pred = probs.max(0)
    c = probs.shape[0]
    area = torch.bincount(pred.ravel(), minlength=c)
    total = torch.zeros(c, device=top.device, dtype=top.dtype).scatter_add_(0, pred.ravel(), top.ravel())
    area_np, total_np, pred_np = area.cpu().numpy(), total.cpu().numpy(), pred.cpu().numpy()
    return {"pred_area": area_np.astype(np.int64),
            "mean_prob": (total_np / np.maximum(area_np, 1)).astype(np.float32),
            "gt_present": np.bincount(gt[gt < c].ravel(), minlength=c) > 0,
            "iou_raw": per_image_iou(confusion_matrix(pred_np, gt, c))}


def load_members(spec: dict, fold: int, device, overrides: list[str]) -> list:
    out = []
    for name, folds in spec.items():
        cfg_path, ckpt = folds[str(fold)].split(":", 1)
        cfg = load_config(cfg_path, overrides)
        out.append((name, cfg, load_inference_model(build_model(cfg), ckpt, device)))
    return out


@torch.no_grad()
def fold_batches(members: list, fold: int, device):
    """Yield (member probabilities M x B x C x H x W, GT masks, image indices) of one validation fold."""
    _, loader = build_loaders(members[0][1], fold, debug=False)
    for batch in loader:
        images = batch["image"].to(device)
        probs = []
        for _, cfg, model in members:
            with autocast(device, cfg.train.amp):
                logits = forward_tta(model, images, cfg.input.pad_multiple, TTA)["logits"]
            probs.append(logits.float().softmax(1))
        yield torch.stack(probs), batch["mask"].numpy(), batch["index"].tolist()


def mix(probs: torch.Tensor, weights) -> torch.Tensor:
    return (probs * torch.as_tensor(weights, dtype=probs.dtype, device=probs.device).view(-1, 1, 1, 1, 1)).sum(0)


def collect(args):
    spec, device, log = json.loads(Path(args.members).read_text()), get_device(), get_logger()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = weight_grid(len(spec), args.steps)
    for fold in args.folds:
        path = out / f"fold{fold}.npz"
        if path.exists():
            log.info(f"{path} exists, skipped")
            continue
        members = load_members(spec, fold, device, args.set)
        items, index = [[] for _ in grid], []
        for probs, gts, idx in fold_batches(members, fold, device):
            index += idx
            for w, row in enumerate(grid):
                avg = mix(probs, row)
                for k in range(len(idx)):
                    items[w].append(probs_stats(avg[k], gts[k]))
            log.info(f"fold {fold}: {len(index)} images")
        # W x N x C; gt_present does not depend on the weights
        arrays = {key: np.stack([np.stack([s[key] for s in it]) for it in items]) for key in
                  ("pred_area", "mean_prob", "iou_raw")}
        np.savez_compressed(path, index=np.array(index), gt_present=np.stack([s["gt_present"] for s in items[0]]),
                            grid=grid, names=np.array(list(spec)), **arrays)
        del members


def stats_at(data: dict, w: int) -> dict:
    """The per-image statistics of weight candidate w, over all folds in `data`."""
    out = {k: np.concatenate([data[f][k][w] for f in data]) for k in ("pred_area", "mean_prob", "iou_raw")}
    out["gt_present"] = np.concatenate([data[f]["gt_present"] for f in data])
    out["presence_prob"] = np.full(out["pred_area"].shape, np.nan, np.float32)
    return {k: out[k] for k in STAT_KEYS}


def filtered(stats: dict, th: dict) -> float:
    return float(approx_iou(stats, drop_mask(stats, th)).mean())


def fit(data: dict, n_candidates: int, first: int = 0) -> dict:
    """The weight candidate with the best filtered score, each with thresholds fitted to it.
    Candidate `first` (the grid point closest to equal weights) is tried first, so it wins ties."""
    best = None
    for w in [first] + [i for i in range(n_candidates) if i != first]:
        stats = stats_at(data, w)
        th = fit_thresholds(stats)
        score = filtered(stats, th)
        if best is None or score > best["score"] + 1e-12:
            best = {"w": w, "score": score, "thresholds": th}
    return best


def equal_index(grid: np.ndarray) -> int:
    """The grid point closest to equal weights; with three members and steps of 0.1 this is
    (0.3, 0.3, 0.4), because 1/3 is not on the grid."""
    return int(np.abs(grid - 1 / grid.shape[1]).sum(1).argmin())


def select(args):
    log = get_logger()
    data = {int(p.stem[4:]): dict(np.load(p)) for p in sorted(Path(args.dir).glob("fold*.npz"))}
    grid, names = next(iter(data.values()))["grid"], next(iter(data.values()))["names"].tolist()
    eq, baseline = equal_index(grid), load_thresholds(args.baseline)
    held = {}
    for f in data:
        rest = {k: v for k, v in data.items() if k != f}
        part, part_eq = fit(rest, len(grid), eq), fit_thresholds(stats_at(rest, eq))
        test = stats_at({f: data[f]}, part["w"])
        test_eq = stats_at({f: data[f]}, eq)
        held[f] = {"weights": grid[part["w"]].tolist(), "thresholds": {str(k): v for k, v in part["thresholds"].items()},
                   "equal_thresholds": {str(k): v for k, v in part_eq.items()},
                   "raw_equal": float(test_eq["iou_raw"].mean()), "baseline": filtered(test_eq, baseline),
                   "thresholds_only": filtered(test_eq, part_eq), "weights_and_thresholds": filtered(test, part["thresholds"])}
        log.info(f"fold {f}: weights {held[f]['weights']} raw {held[f]['raw_equal']:.4f} baseline {held[f]['baseline']:.4f} "
                 f"thresholds {held[f]['thresholds_only']:.4f} both {held[f]['weights_and_thresholds']:.4f}")
    final = fit(data, len(grid), eq)
    table = []
    for w, row in enumerate(grid):
        s = stats_at(data, w)
        table.append({"weights": row.tolist(), "raw": float(s["iou_raw"].mean()), "baseline": filtered(s, baseline)})
    meta = {"names": names, "weights": grid[final["w"]].tolist(), "oof_filtered_approx": final["score"],
            "tta": TTA, "folds": sorted(data)}
    save_thresholds(final["thresholds"], args.out, meta)
    Path(args.dir, "select.json").write_text(json.dumps({"names": names, "held_out": held, "final": meta, "grid": table}, indent=1))
    log.info(f"final weights {dict(zip(names, meta['weights']))}, OOF filtered (approx.) {final['score']:.4f} -> {args.out}")


def exact(args):
    """Exact filtered scores on every fold: the baseline (equal weights, old thresholds) against the
    pairs fitted without that fold. Without select.json only the baseline is scored."""
    spec, device = json.loads(Path(args.members).read_text()), get_device()
    select_json = Path(args.dir, "select.json")
    held = json.loads(select_json.read_text())["held_out"] if select_json.exists() else {}
    baseline = load_thresholds(args.baseline)
    n, out = len(spec), {}
    for fold in args.folds:
        arms = {"baseline": ([1 / n] * n, baseline)}
        if str(fold) in held:
            h = held[str(fold)]
            arms["thresholds_only"] = ([1 / n] * n, {int(k): v for k, v in h["equal_thresholds"].items()})
            arms["weights_and_thresholds"] = (h["weights"], {int(k): v for k, v in h["thresholds"].items()})
        metrics = {k: SegMetric() for k in arms}
        members = load_members(spec, fold, device, args.set)
        for probs, gts, idx in fold_batches(members, fold, device):
            for key, (weights, th) in arms.items():
                logp = mix(probs, weights).clamp_min(1e-8).log().cpu().numpy()
                for k, i in enumerate(idx):
                    metrics[key].update(apply_filter(logp[k], th), gts[k], i)
        out[fold] = {k: m.official() for k, m in metrics.items()}
        get_logger().info(f"fold {fold}: {out[fold]}")
        del members
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


@torch.no_grad()
def scale_probs(model, cfg, images: torch.Tensor, scale: float, device) -> torch.Tensor:
    """hflip-TTA softmax of the images upscaled by `scale`, resized back to the input size.
    The mean over scales equals forward_tta with ["hflip", "x<scale>", ...], since every scale has two passes."""
    x = images if scale == 1 else F.interpolate(images, scale_factor=scale, mode="bilinear", align_corners=False)
    with autocast(device, cfg.train.amp):
        p = forward_tta(model, x, cfg.input.pad_multiple, ["hflip"])["logits"].float().softmax(1)
    return p if scale == 1 else F.interpolate(p, size=images.shape[-2:], mode="bilinear", align_corners=False)


def arms(args):
    """v7: raw and filtered scores of fixed ensemble variants ("arms") on one fold. An arm is a subset of
    the members with weights and a list of TTA scales (always with hflip); every (member, scale) pair is
    run once per batch and shared by the arms that use it."""
    job, device, log = json.loads(Path(args.spec).read_text()), get_device(), get_logger()
    th, arms_ = load_thresholds(args.thresholds), job["arms"]
    used = sorted({(m, s) for a in arms_.values() for m in a["weights"] for s in a["scales"]})
    spec = {m: job["members"][m] for m in sorted({m for m, _ in used})}
    members = {name: (model, cfg) for name, cfg, model in load_members(spec, args.fold, device, args.set)}
    _, loader = build_loaders(next(iter(members.values()))[1], args.fold, debug=False)
    metrics = {k: {"raw": SegMetric(), "filtered": SegMetric()} for k in arms_}
    n = 0
    for batch in loader:
        images, gts, idx = batch["image"].to(device), batch["mask"].numpy(), batch["index"].tolist()
        probs = {(m, s): scale_probs(*members[m], images, s, device) for m, s in used}
        for key, arm in arms_.items():
            total = sum(arm["weights"].values()) * len(arm["scales"])
            avg = sum(w / total * probs[m, s] for m, w in arm["weights"].items() for s in arm["scales"])
            logp = avg.clamp_min(1e-8).log().cpu().numpy()
            for k, i in enumerate(idx):
                metrics[key]["raw"].update(logp[k].argmax(0), gts[k], i)
                metrics[key]["filtered"].update(apply_filter(logp[k], th), gts[k], i)
        n += len(idx)
        if n % 200 < len(idx):
            log.info(f"fold {args.fold}: {n} images")
    out = {k: {kind: m.official() for kind, m in v.items()} for k, v in metrics.items()}
    for k, v in out.items():
        log.info(f"{k}: raw {v['raw']:.4f} filtered {v['filtered']:.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--members", required=True, help="JSON: {name: {fold: config.yaml:best.pt}}")
    c.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    c.add_argument("--steps", type=int, default=10, help="weight grid resolution: multiples of 1/steps")
    c.add_argument("--out", required=True)
    c.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    s = sub.add_parser("select")
    s.add_argument("--dir", required=True)
    s.add_argument("--baseline", required=True)
    s.add_argument("--out", required=True)
    e = sub.add_parser("exact")
    e.add_argument("--members", required=True)
    e.add_argument("--dir", required=True)
    e.add_argument("--baseline", required=True)
    e.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    e.add_argument("--out", required=True)
    e.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = sub.add_parser("arms")
    a.add_argument("--spec", required=True, help="JSON: {members: {name: {fold: config.yaml:best.pt}}, "
                                                 "arms: {arm: {weights: {name: w}, scales: [1.0, ...]}}}")
    a.add_argument("--thresholds", required=True)
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--out", required=True)
    a.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    {"collect": collect, "select": select, "exact": exact, "arms": arms}[args.cmd](args)


if __name__ == "__main__":
    main()
