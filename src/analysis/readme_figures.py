"""Figures for the top of README.md: the best submission (S39) and how its model trains.

Writes into --out (default dev/figures/readme):
    architecture.png     S39 pipeline: E55 (DPT + DINOv3 ViT-L/16 at x2) on five folds, hflip TTA,
                         mean of the fold models, class-presence filter
    training_curves.png  E50 (60 epochs), then E54 (10 epochs at x1.5), then E55 (10 epochs at x2) on all five
                         folds; fold-0 losses
    per_class_iou.png    per-class validation IoU of E50, E54 and E55 at the best epoch, mean of the five folds

Reads outputs/lab/ and outputs/gpu5090/ (metrics.csv) only. Usage (from the repository root):
    python src/analysis/readme_figures.py --out dev/figures/readme
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
import report_figures as rf  # noqa: E402  (shared style and palette)
from src.constants import CLASS_NAMES  # noqa: E402

C, INK, MUTED = rf.C, rf.INK, rf.MUTED
LAB = "outputs/lab"
E50 = [f"{LAB}/e50_dpt_vitl_dinov3/fold{k}/metrics.csv" for k in range(5)]
E54 = [f"{LAB}/e54_e50_hr15_ft10/fold{k}/metrics.csv" for k in range(5)]
E55 = [f"outputs/gpu5090/e55_e54_hr20_ft10/fold{k}/metrics.csv" for k in range(5)]


def rows(path):
    return list(csv.DictReader(open(path)))


def col(path, key):
    return np.array([float(r[key]) for r in rows(path)])


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


# ---------------------------------------------------------------- architecture
def box(ax, x, y, w, h, title, body="", fc="#f4f3ee", ec=MUTED, tc=INK, size=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12", fc=fc, ec=ec, lw=0.9))
    if body:
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=size, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=size - 1.2, color=INK,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, fontweight="bold", color=tc)


def arrow(ax, p, q, label="", color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, label, ha="center", va="bottom", fontsize=6.2,
                color=MUTED)


def architecture(out):
    vit, ens = "#e3edfb", "#fdf0dc"
    fig, ax = plt.subplots(figsize=(13.5, 3.5))
    ax.set_xlim(0, 27.25)
    ax.set_ylim(1.6, 8.6)
    ax.axis("off")
    y0, h = 3.9, 3.1          # model row
    ym = y0 + h / 2

    # input
    box(ax, 0.1, y0, 2.6, h, "Input image", "600 x 800 RGB\nNormal, Rain,\nSnow, Fallen\n(test also has\nFog, Dust)")

    # E55 on five folds
    ax.text(3.2, 8.15, "E55 x 5 folds  (one model per fold, equal weights)", fontsize=7.6, fontweight="bold", color=C[0])
    box(ax, 3.2, y0, 2.7, h, "Upscale x2", "bilinear\n1200 x 1600,\npadded to\n1216 x 1600\n(16 px patch =\n~8 px of original)",
        fc=vit, ec=C[0])
    box(ax, 6.4, y0, 4.0, h, "DINOv3 ViT-L/16", "timm vit_large_patch16_\ndinov3.lvd1689m, 0.3B params\n"
        "24 transformer blocks; tokens\ntaken after blocks 6, 12, 18, 24\nencoder lr x0.1", fc=vit, ec=C[0])
    box(ax, 10.9, y0, 4.0, h, "DPT decoder", "reassemble tokens to strides\n4 / 8 / 16 / 32\n(256 / 512 / 1024 / 1024 ch,\n"
        "readout = concat)\nRefineNet-style fusion, 256 ch\nhead -> 16 logits", fc=vit, ec=C[0])
    box(ax, 15.4, y0, 2.8, h, "Back to 600 x 800", "crop padding,\nbilinear resize\nof the logits\n\n+ hflip TTA\n(mean of softmax)",
        fc=vit, ec=C[0])

    # averaging and post-processing
    box(ax, 18.75, y0 + 0.25, 2.85, 2.6, "Mean over folds", "of class probabilities\n5 models x 2 views\n(image, hflip)\n= 10 maps",
        fc=ens, ec=C[3])
    box(ax, 22.0, y0 + 0.25, 3.15, 2.6, "Presence filter", "per image and class:\ndrop the class if its area\nor mean probability is\n"
        "below a per-class\nthreshold (fitted on OOF)", fc=ens, ec=C[3])
    box(ax, 25.55, y0 + 0.25, 1.6, 2.6, "Mask", "argmax\n-> RLE\n-> Kaggle\ncsv", fc=ens, ec=C[3])

    for x0, x1 in ((2.7, 3.2), (5.9, 6.4), (10.4, 10.9), (14.9, 15.4), (18.2, 18.75), (21.6, 22.0), (25.15, 25.55)):
        arrow(ax, (x0, ym), (x1, ym))

    # training note and scores
    ax.text(3.2, 3.35, "Training (three stages per fold, each starting from the previous checkpoint)", fontsize=7.0,
            fontweight="bold", color=INK)
    ax.text(3.2, 3.0, "E50: 60 epochs at native size, 512 x 512 crops, batch 8, lr 3e-4 (RTX A5000)\n"
            "E54: 10 epochs on inputs upscaled x1.5, 768 x 768 crops, batch 4, lr 5e-5 (RTX A5000)\n"
            "E55: 10 epochs on inputs upscaled x2, 1024 x 1024 crops, batch 4, lr 2.5e-5 (RTX 5090)",
            fontsize=6.5, va="top", color=INK, linespacing=1.5)
    ax.text(15.4, 3.0, "loss: CE + 0.5 x per-image Lovasz (all classes)\nAdamW, cosine, EMA 0.999, grad clip 1.0, bf16\n"
            "hflip + colour jitter; encoder lr x0.1\n5-fold GroupKFold on 50-frame blocks",
            fontsize=6.5, va="top", color=INK, linespacing=1.5)
    ax.text(22.0, 3.0, "S39 (best submission)\nKaggle public 0.7486\n5-fold leakage-free 0.7811", fontsize=8.2,
            fontweight="bold", color=INK, va="top", linespacing=1.4)
    save(fig, out, "architecture.png")


# ---------------------------------------------------------------- training curves
def training_curves(out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    s54, s55 = "#fdf0dc", "#fbe3c2"
    for ax_ in (a, b):
        ax_.axvspan(60.5, 70.5, color=s54, zorder=0)
        ax_.axvspan(70.5, 80.5, color=s55, zorder=0)
    a.text(65.5, 0.605, "E54:\nx1.5", ha="center", fontsize=6.8, color=INK)
    a.text(75.5, 0.605, "E55:\nx2", ha="center", fontsize=6.8, color=INK)
    a.text(30, 0.605, "E50: DPT + DINOv3 ViT-L/16, native size", ha="center", fontsize=6.8, color=INK)
    for k in range(5):
        v50, v54, v55 = (col(p[k], "val_official") for p in (E50, E54, E55))
        e50 = np.arange(1, len(v50) + 1)
        e54 = np.arange(61, 61 + len(v54))
        e55 = np.arange(71, 71 + len(v55))
        a.plot(e50, v50, color=C[k], lw=1.3,
               label=f"fold {k}: {v50.max():.4f} -> {v54.max():.4f} -> {v55.max():.4f}")
        a.plot(np.r_[60, e54], np.r_[v50[-1], v54], color=C[k], lw=1.9)
        a.plot(np.r_[70, e55], np.r_[v54[-1], v55], color=C[k], lw=1.9)
        a.plot([e55[-1]], [v55[-1]], "o", color=C[k], ms=3.5)
    a.set_xlim(1, 81)
    a.set_ylim(0.59, 0.83)
    a.set_xlabel("Epoch")
    a.set_ylabel("Validation score (official metric, raw)")
    a.set_title("Validation score on each held-out fold", fontsize=8.5, color=INK)
    a.legend(fontsize=6.4, frameon=False, loc="lower right", bbox_to_anchor=(0.80, 0.10),
             title="best E50 -> best E54 -> best E55", title_fontsize=6.4)

    k = 0
    for key, name, c in (("train_loss", "train loss", C[0]), ("val_loss", "validation loss", C[1])):
        v = np.r_[col(E50[k], key), col(E54[k], key), col(E55[k], key)]
        b.plot(np.arange(1, len(v) + 1), v, color=c, lw=1.5, label=name)
    b.set_xlim(1, 81)
    b.set_xlabel("Epoch")
    b.set_ylabel("CE + 0.5 x Lovasz")
    b.set_title("Fold 0 losses (E50, then E54, then E55)", fontsize=8.5, color=INK)
    b.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "training_curves.png")


# ---------------------------------------------------------------- per-class IoU
def best_row(path):
    r = rows(path)
    return r[int(np.argmax([float(x["val_official"]) for x in r]))]


def per_class(paths):
    return np.array([[float(best_row(p)[f"val_iou_c{c}"]) for c in range(16)] for p in paths]).mean(0)


def per_class_iou(out):
    items = [("E50: DPT + ViT-L/16", per_class(E50), "#9AA5B1"), ("E54: E50 fine-tuned at x1.5", per_class(E54), "#8FB8EA"),
             ("E55: E54 fine-tuned at x2", per_class(E55), C[0])]
    order = np.argsort(items[2][1])
    x = np.arange(16)
    w = 0.27
    fig, ax = plt.subplots(figsize=(11.0, 3.2))
    for i, (name, v, c) in enumerate(items):
        ax.bar(x + (i - 1) * w, v[order], w, color=c, label=f"{name} (mean {v.mean():.3f})")
    for xi, v in zip(x, items[2][1][order]):
        ax.text(xi + w, v + 0.012, f"{v:.2f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} {CLASS_NAMES[c]}" for c in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Validation IoU per class")
    ax.set_title("Per-class IoU at the best epoch, mean of the five folds (sorted by E55)", fontsize=8.5, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=3)
    save(fig, out, "per_class_iou.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dev/figures/readme")
    out = Path(ap.parse_args().out)
    architecture(out)
    training_curves(out)
    per_class_iou(out)


if __name__ == "__main__":
    main()
