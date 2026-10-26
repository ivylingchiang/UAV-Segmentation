"""Figures generated during training and evaluation (all text in English)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.constants import CLASS_NAMES, NUM_CLASSES

# Same palette as dev/01_dataset.md so figures are comparable.
PALETTE = np.array([
    [135, 206, 235], [34, 139, 34], [128, 64, 128], [152, 251, 152],
    [220, 20, 60], [107, 142, 35], [0, 100, 0], [0, 80, 80],
    [244, 164, 96], [255, 140, 0], [255, 215, 0], [154, 205, 50],
    [190, 153, 153], [0, 0, 255], [85, 107, 47], [139, 0, 0],
], dtype=np.uint8)


def colorize(mask: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(mask, 0, NUM_CLASSES - 1)]


def _save(fig, path: Path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_curves(metrics_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(metrics_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df.epoch, df.train_loss, "o-", ms=3, label="train loss")
    ax.plot(df.epoch, df.val_loss, "o-", ms=3, label="val loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy"); ax.set_title("Loss curves"); ax.legend()
    _save(fig, out_dir / "loss_curve.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df.epoch, df.val_official, "o-", ms=3, lw=2, color="black", label="val (official, all)")
    for col in [c for c in df.columns if c.startswith("val_official_")]:
        ax.plot(df.epoch, df[col], "--", lw=1, label=col.replace("val_official_", ""))
    best = df.val_official.idxmax()
    ax.scatter(df.epoch[best], df.val_official[best], color="red", zorder=5,
               label=f"best = {df.val_official[best]:.4f} (epoch {df.epoch[best]})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Official score"); ax.set_title("Validation score"); ax.legend(fontsize=8)
    _save(fig, out_dir / "score_curve.png")

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(df.epoch, df.lr, "o-", ms=3)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Learning rate (end of epoch)"); ax.set_title("Learning rate schedule")
    _save(fig, out_dir / "lr_curve.png")


def plot_confusion(conf: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 7))
    im = ax.imshow(conf, cmap="Blues", vmin=0, vmax=1)
    names = [f"{c} {n}" for c, n in enumerate(CLASS_NAMES)]
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(names, fontsize=8)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            if conf[r, c] >= 0.01:
                ax.text(c, r, f"{conf[r, c]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if conf[r, c] > 0.6 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.set_title("Row-normalized confusion matrix (validation)")
    fig.colorbar(im, fraction=0.046)
    _save(fig, out_path)


def plot_per_class(iou: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(NUM_CLASSES), iou, color=PALETTE / 255, edgecolor="black")
    for c, v in enumerate(iou):
        ax.text(c, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels([f"{c} {n}" for c, n in enumerate(CLASS_NAMES)], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("IoU (per-image definition)")
    ax.set_title(f"Per-class IoU on validation (mean = {iou.mean():.4f})")
    _save(fig, out_path)


def plot_predictions(samples: dict, mean, std, out_path: Path) -> None:
    """samples: {weather: [(index, image_tensor, gt, pred), ...]}"""
    rows = [(w, s) for w, items in samples.items() for s in items]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 2.9 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (weather, (idx, img_t, gt, pred)) in enumerate(rows):
        img = img_t.permute(1, 2, 0).numpy() * np.array(std) + np.array(mean)
        err = np.zeros((*gt.shape, 3), np.uint8)
        err[gt != pred] = [255, 0, 0]
        for c, (a, t) in enumerate(zip([np.clip(img, 0, 1), colorize(gt), colorize(pred), err],
                                       ["Image", "Ground truth", "Prediction", "Errors (red)"])):
            axes[r, c].imshow(a); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(t)
        acc = (gt == pred).mean()
        axes[r, 0].text(-20, gt.shape[0] / 2, f"{weather}\nimg {idx}\npix acc {acc:.3f}",
                        ha="right", va="center", fontsize=9)
    fig.tight_layout()
    _save(fig, out_path)
