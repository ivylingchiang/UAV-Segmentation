"""Post-hoc analysis of a trained run on its validation fold.

Measures how much of the score is lost to class-presence errors (predicting classes that are
absent from an image), sweeps a class-level minimum-area filter, groups the confusion matrix
by super-category, and renders qualitative test predictions. All figures use English text.

Usage:
    python src/analysis/run_analysis.py --config configs/e01_unet_r34.yaml \
        --ckpt outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0/best.pt \
        --test-masks outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0/test_masks.zip \
        --out dev/figures/e01
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config  # noqa: E402
from src.constants import CLASS_NAMES, NUM_CLASSES, weather_of  # noqa: E402
from src.data.dataset import UAVDataset, read_image  # noqa: E402
from src.data.split import get_fold  # noqa: E402
from src.data.transforms import build_transforms  # noqa: E402
from src.engine.common import get_device, load_inference_model  # noqa: E402
from src.models.factory import build_model, forward_padded  # noqa: E402
from src.utils.metric import confusion_matrix, per_image_iou  # noqa: E402
from src.utils.plots import PALETTE, colorize  # noqa: E402

AREA_THRESHOLDS = [0, 25, 50, 100, 200, 400, 800, 1600, 3200]
GROUPS = {"Sky/bg": [0], "Trees": [1, 5, 7, 11, 14], "Ground": [2, 3, 8],
          "Houses": [4, 9, 10, 15], "Objects": [6, 12, 13]}


def _save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def boundary_density(mask: np.ndarray) -> float:
    d = (mask[1:, :] != mask[:-1, :])[:, :-1] | (mask[:, 1:] != mask[:, :-1])[:-1, :]
    return float(d.mean())


def filtered_prediction(logits: np.ndarray, pred: np.ndarray, threshold: int) -> np.ndarray:
    """Class-level presence filter: drop every class whose predicted area is below `threshold`
    and reassign its pixels to the next most probable remaining class. Runs on CPU (numpy)."""
    if threshold <= 0:
        return pred
    counts = np.bincount(pred.ravel(), minlength=NUM_CLASSES)
    drop = (counts > 0) & (counts < threshold)
    if not drop.any():
        return pred
    masked = logits.copy()
    masked[drop] = -np.inf
    return masked.argmax(0)


@torch.no_grad()
def analyze_validation(cfg, ckpt, fold):
    device = get_device()
    model = load_inference_model(build_model(cfg), ckpt, device)
    _, val_ids = get_fold(cfg, fold)
    loader = DataLoader(UAVDataset(cfg.data.root, val_ids, build_transforms(cfg, "val")),
                        batch_size=cfg.eval.batch_size, num_workers=0)
    rec = {k: [] for k in ["index", "raw", "oracle", "fp", "fn", "n_gt", "n_pred", "boundary"]}
    sweep = {t: [] for t in AREA_THRESHOLDS}
    fp_count = np.zeros(NUM_CLASSES)        # images where class is predicted but absent
    absent_count = np.zeros(NUM_CLASSES)    # images where class is absent from GT
    conf_total = np.zeros((NUM_CLASSES, NUM_CLASSES + 1), np.int64)
    for b, batch in enumerate(loader):
        # Only the forward pass runs on the accelerator; everything else is numpy on CPU.
        logits_b = forward_padded(model, batch["image"].to(device), cfg.input.pad_multiple)["logits"].float().cpu().numpy()
        if b % 25 == 0:
            print(f"validation batch {b}/{len(loader)}", flush=True)
        for k, idx in enumerate(batch["index"].tolist()):
            logits, gt = logits_b[k], batch["mask"][k].numpy()
            pred = logits.argmax(0)
            conf = confusion_matrix(pred, gt)
            conf_total += conf
            gt_present = np.bincount(gt.ravel(), minlength=NUM_CLASSES) > 0
            pr_present = np.bincount(pred.ravel(), minlength=NUM_CLASSES) > 0
            fp, fn = pr_present & ~gt_present, gt_present & ~pr_present
            fp_count += fp
            absent_count += ~gt_present
            # Oracle presence: only classes that exist in the GT may be predicted.
            masked = logits.copy()
            masked[~gt_present] = -np.inf
            oracle = masked.argmax(0)
            rec["index"].append(idx)
            rec["raw"].append(per_image_iou(conf).mean())
            rec["oracle"].append(per_image_iou(confusion_matrix(oracle, gt)).mean())
            rec["fp"].append(int(fp.sum())); rec["fn"].append(int(fn.sum()))
            rec["n_gt"].append(int(gt_present.sum())); rec["n_pred"].append(int(pr_present.sum()))
            rec["boundary"].append(boundary_density(gt))
            for t in AREA_THRESHOLDS:
                p = filtered_prediction(logits, pred, t)
                sweep[t].append(per_image_iou(confusion_matrix(p, gt)).mean())
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["fp_count"], rec["absent_count"] = fp_count, absent_count
    return rec, {t: float(np.mean(v)) for t, v in sweep.items()}, fp_count / np.maximum(absent_count, 1), conf_total


def fig_score_distribution(rec, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].hist(rec["raw"], bins=40, color="#4C72B0", edgecolor="black")
    axes[0].axvline(rec["raw"].mean(), color="red", ls="--", label=f"mean = {rec['raw'].mean():.4f}")
    axes[0].set_xlabel("Per-image official score"); axes[0].set_ylabel("Images")
    axes[0].set_title("Distribution of per-image scores (validation)"); axes[0].legend()
    weathers = ["Normal", "Rain", "Snow", "Fallen"]
    data = [rec["raw"][[weather_of(i) == w for i in rec["index"]]] for w in weathers]
    bp = axes[1].boxplot(data, patch_artist=True, showfliers=True)
    for patch, col in zip(bp["boxes"], ["#4C72B0", "#55A868", "#8172B2", "#C44E52"]):
        patch.set_facecolor(col)
    axes[1].set_xticks(range(1, 5)); axes[1].set_xticklabels(weathers)
    axes[1].set_ylabel("Per-image official score"); axes[1].set_title("Per-image scores by weather")
    _save(fig, out / "score_distribution.png")


def fig_presence(rec, sweep, fp_rate, out):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
    bins = np.arange(-0.5, 9.5)
    axes[0].hist(rec["fp"], bins=bins, alpha=0.75, label=f"false-positive classes (mean {rec['fp'].mean():.2f})",
                 color="#C44E52", edgecolor="black")
    axes[0].hist(rec["fn"], bins=bins, alpha=0.6, label=f"missed classes (mean {rec['fn'].mean():.2f})",
                 color="#4C72B0", edgecolor="black")
    axes[0].set_xlabel("Classes per image"); axes[0].set_ylabel("Images")
    axes[0].set_title("Presence errors per validation image"); axes[0].legend(fontsize=8)

    # Rates from fewer than MIN_ABSENT images are unreliable and drawn in gray.
    MIN_ABSENT = 20
    n_abs = rec["absent_count"].astype(int)
    colors = [PALETTE[c] / 255 if n_abs[c] >= MIN_ABSENT else (0.85, 0.85, 0.85) for c in range(NUM_CLASSES)]
    rates = np.where(n_abs >= MIN_ABSENT, fp_rate * 100, 0)
    axes[1].bar(range(NUM_CLASSES), rates, color=colors, edgecolor="black")
    for c in range(NUM_CLASSES):
        label = f"n={n_abs[c]}" if n_abs[c] >= MIN_ABSENT else f"n={n_abs[c]}\n(too few)"
        axes[1].text(c, rates[c] + 1, label, ha="center", fontsize=6, rotation=90, va="bottom")
    axes[1].set_xticks(range(NUM_CLASSES))
    axes[1].set_xticklabels([f"{c} {n}" for c, n in enumerate(CLASS_NAMES)], rotation=50, ha="right", fontsize=7)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% of images where the class is absent")
    axes[1].set_title("False-positive rate (n = images where the class is absent)")

    ts = list(sweep)
    axes[2].plot(range(len(ts)), [sweep[t] for t in ts], "o-", label="class-level area filter")
    axes[2].axhline(rec["raw"].mean(), color="gray", ls=":", label=f"no filter = {rec['raw'].mean():.4f}")
    axes[2].axhline(rec["oracle"].mean(), color="green", ls="--",
                    label=f"oracle presence = {rec['oracle'].mean():.4f}")
    axes[2].set_xticks(range(len(ts))); axes[2].set_xticklabels(ts)
    axes[2].set_xlabel("Minimum predicted area to keep a class (pixels)"); axes[2].set_ylabel("Official score")
    axes[2].set_title("Class-presence filtering on validation"); axes[2].legend(fontsize=8)
    _save(fig, out / "presence_analysis.png")


def fig_score_vs_boundary(rec, out):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    colors = {"Normal": "#4C72B0", "Rain": "#55A868", "Snow": "#8172B2", "Fallen": "#C44E52"}
    for w, c in colors.items():
        m = np.array([weather_of(i) == w for i in rec["index"]])
        ax.scatter(rec["boundary"][m] * 100, rec["raw"][m], s=8, alpha=0.6, color=c, label=w)
    r = np.corrcoef(rec["boundary"], rec["raw"])[0, 1]
    ax.set_xlabel("Boundary pixels in GT (% of image)"); ax.set_ylabel("Per-image official score")
    ax.set_title(f"Score vs. label boundary density (Pearson r = {r:.2f})"); ax.legend(markerscale=2)
    _save(fig, out / "score_vs_boundary.png")
    return float(r)


def fig_grouped_confusion(conf, out):
    names = list(GROUPS)
    g = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            g[i, j] = conf[np.ix_(GROUPS[a], GROUPS[b])].sum()
    g_norm = g / g.sum(1, keepdims=True)
    errors = conf[:, :NUM_CLASSES].sum() - np.trace(conf[:, :NUM_CLASSES])
    within = sum(conf[np.ix_(v, v)].sum() - np.trace(conf[np.ix_(v, v)]) for v in GROUPS.values())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    im = axes[0].imshow(g_norm, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(names))); axes[0].set_xticklabels(names)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            axes[0].text(j, i, f"{g_norm[i, j]:.3f}", ha="center", va="center",
                         color="white" if g_norm[i, j] > 0.6 else "black", fontsize=9)
    axes[0].set_xlabel("Predicted group"); axes[0].set_ylabel("Ground-truth group")
    axes[0].set_title("Confusion between super-categories (row-normalized)")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    share = within / errors
    axes[1].bar(["Within the same\nsuper-category", "Across\nsuper-categories"], [share, 1 - share],
                color=["#C44E52", "#4C72B0"], edgecolor="black")
    for k, v in enumerate([share, 1 - share]):
        axes[1].text(k, v + 0.01, f"{v * 100:.1f}%", ha="center")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Share of misclassified pixels")
    axes[1].set_title("Where do the pixel errors come from?")
    _save(fig, out / "grouped_confusion.png")
    return float(share)


def fig_test_predictions(root, masks_zip, out):
    picks = [4050, 4300, 4500, 4700, 4810, 4850, 4910, 4960]
    labels = ["Normal", "Rain", "Snow", "Fallen", "Fog", "Fog", "Dust", "Dust"]
    zf = zipfile.ZipFile(masks_zip)
    fig, axes = plt.subplots(4, 4, figsize=(16, 12.4))
    for k, (i, lab) in enumerate(zip(picks, labels)):
        img = read_image(Path(root) / "test" / "imgs" / f"{i}.png")
        mask = cv2.imdecode(np.frombuffer(zf.read(f"{i}.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        r, c = divmod(k, 2)
        axes[r, 2 * c].imshow(img); axes[r, 2 * c + 1].imshow(colorize(mask))
        axes[r, 2 * c].set_title(f"test {i} ({lab})", fontsize=10)
        axes[r, 2 * c + 1].set_title(f"prediction, {len(np.unique(mask))} classes", fontsize=10)
        axes[r, 2 * c].axis("off"); axes[r, 2 * c + 1].axis("off")
    fig.suptitle("Baseline predictions on test images: seen weather (rows 1-2) and unseen Fog / Dust (rows 3-4)",
                 fontsize=13)
    fig.tight_layout()
    _save(fig, out / "test_predictions.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--test-masks", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    cache = out / "analysis_cache.npz"
    if cache.exists():
        # Re-plot without rerunning the model.
        z = np.load(cache, allow_pickle=True)
        rec = z["rec"].item(); sweep = z["sweep"].item(); fp_rate = z["fp_rate"]; conf = z["conf"]
    else:
        rec, sweep, fp_rate, conf = analyze_validation(cfg, args.ckpt, args.fold)
        np.savez(cache, rec=rec, sweep=sweep, fp_rate=fp_rate, conf=conf)
    fig_score_distribution(rec, out)
    fig_presence(rec, sweep, fp_rate, out)
    r = fig_score_vs_boundary(rec, out)
    within = fig_grouped_confusion(conf, out)
    if args.test_masks:
        fig_test_predictions(cfg.data.root, args.test_masks, out)

    best_t = max(sweep, key=sweep.get)
    summary = {
        "val_official_raw": float(rec["raw"].mean()),
        "val_official_oracle_presence": float(rec["oracle"].mean()),
        "area_filter_sweep": sweep,
        "best_area_threshold": best_t,
        "fp_classes_per_image": float(rec["fp"].mean()),
        "fn_classes_per_image": float(rec["fn"].mean()),
        "gt_classes_per_image": float(rec["n_gt"].mean()),
        "pred_classes_per_image": float(rec["n_pred"].mean()),
        "fp_rate_per_class": {CLASS_NAMES[c]: float(v) for c, v in enumerate(fp_rate)},
        "absent_images_per_class": {CLASS_NAMES[c]: int(v) for c, v in enumerate(rec["absent_count"])},
        "per_image_score": {"min": float(rec["raw"].min()), "p10": float(np.percentile(rec["raw"], 10)),
                            "median": float(np.median(rec["raw"])), "max": float(rec["raw"].max())},
        "score_vs_boundary_pearson": r,
        "error_share_within_super_category": within,
    }
    with open(out / "analysis.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
