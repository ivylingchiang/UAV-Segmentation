"""Figures for the top of README.md: the best submission (S32) and how its members train.

Writes into --out (default dev/figures/readme):
    architecture.png     S32 pipeline: E54 (DPT + DINOv3 ViT-L/16 at x1.5) and E52b (U-Net + DINOv3 ConvNeXt-S),
                         five folds each, hflip TTA, weighted average, class-presence filter
    training_curves.png  E50 (60 epochs) then E54 (10 epochs at x1.5) on all five folds; fold-0 losses
    per_class_iou.png    per-class validation IoU of E50, E54 and E52b at the best epoch, mean of the five folds

Reads outputs/lab/ and outputs/kaggle/ (metrics.csv) only. Usage (from the repository root):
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
E52B = ["outputs/kaggle/v9_c32/outputs/e52b_dinov3_small_enclr01/fold0/metrics.csv"] + \
       [f"{LAB}/e52b_dinov3_small_enclr01/fold{k}/metrics.csv" for k in range(1, 5)]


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
    vit, cnn, ens = "#e3edfb", "#e4f5ec", "#fdf0dc"
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 27.25)
    ax.set_ylim(0, 11.2)
    ax.axis("off")

    # input
    box(ax, 0.1, 4.3, 2.6, 2.6, "Input image", "600 x 800 RGB\nNormal, Rain,\nSnow, Fallen\n(test also has\nFog, Dust)")

    # E54 branch
    ax.text(3.2, 10.85, "E54 x 5 folds  (ensemble weight 0.8)", fontsize=7.6, fontweight="bold", color=C[0])
    box(ax, 3.2, 7.4, 2.7, 3.1, "Upscale x1.5", "bilinear\n900 x 1200,\npadded to a\nmultiple of 32\n(16 px patch =\n~11 px of original)",
        fc=vit, ec=C[0])
    box(ax, 6.4, 7.4, 4.0, 3.1, "DINOv3 ViT-L/16", "timm vit_large_patch16_\ndinov3.lvd1689m, 0.3B params\n"
        "24 transformer blocks; tokens\ntaken after blocks 6, 12, 18, 24\nencoder lr x0.1", fc=vit, ec=C[0])
    box(ax, 10.9, 7.4, 4.0, 3.1, "DPT decoder", "reassemble tokens to strides\n4 / 8 / 16 / 32\n(256 / 512 / 1024 / 1024 ch,\n"
        "readout = concat)\nRefineNet-style fusion, 256 ch\nhead -> 16 logits", fc=vit, ec=C[0])
    box(ax, 15.4, 7.4, 2.8, 3.1, "Back to 600 x 800", "crop padding,\nbilinear resize\nof the logits\n\n+ hflip TTA\n(mean of softmax)",
        fc=vit, ec=C[0])

    # E52b branch
    ax.text(3.2, 4.05, "E52b x 5 folds  (ensemble weight 0.2)", fontsize=7.6, fontweight="bold", color=C[2])
    box(ax, 3.2, 0.6, 2.7, 3.1, "Native size", "600 x 800,\npadded to\n608 x 800\n(reflect)", fc=cnn, ec=C[2])
    box(ax, 6.4, 0.6, 4.0, 3.1, "DINOv3 ConvNeXt-S", "timm convnext_small.\ndinov3_lvd1689m\n4 stages, strides 4 - 32\n"
        "encoder lr x0.1", fc=cnn, ec=C[2])
    box(ax, 10.9, 0.6, 4.0, 3.1, "U-Net decoder", "skip connections from\nevery encoder stage,\nupsampling to full\nresolution\n"
        "head -> 16 logits", fc=cnn, ec=C[2])
    box(ax, 15.4, 0.6, 2.8, 3.1, "Crop to 600 x 800", "crop padding\n\n+ hflip TTA\n(mean of softmax)", fc=cnn, ec=C[2])

    # ensemble and post-processing
    box(ax, 18.75, 4.3, 2.85, 2.6, "Weighted mean", "of class probabilities\n0.8 x E54 + 0.2 x E52b\n(10 models; weights\nfitted on OOF)",
        fc=ens, ec=C[3])
    box(ax, 22.0, 4.3, 3.15, 2.6, "Presence filter", "per image and class:\ndrop the class if its area\nor mean probability is\n"
        "below a per-class\nthreshold (fitted on OOF)", fc=ens, ec=C[3])
    box(ax, 25.55, 4.3, 1.6, 2.6, "Mask", "argmax\n-> RLE\n-> Kaggle\ncsv", fc=ens, ec=C[3])

    arrow(ax, (2.7, 6.3), (3.2, 8.9), rad=-0.25)
    arrow(ax, (2.7, 4.9), (3.2, 2.2), rad=0.25)
    for y in (8.95, 2.15):
        arrow(ax, (5.9, y), (6.4, y))
        arrow(ax, (10.4, y), (10.9, y))
        arrow(ax, (14.9, y), (15.4, y))
    arrow(ax, (18.2, 8.95), (20.2, 6.9), rad=-0.3)
    arrow(ax, (18.2, 2.15), (20.2, 4.3), rad=0.3)
    arrow(ax, (21.6, 5.6), (22.0, 5.6))
    arrow(ax, (25.15, 5.6), (25.55, 5.6))

    # training note and scores
    ax.text(20.9, 3.55, "Training (both members)", fontsize=7.0, fontweight="bold", color=INK)
    ax.text(20.9, 3.25, "loss: CE + 0.5 x per-image Lovasz (all classes)\nAdamW, cosine, EMA 0.999, grad clip 1.0\n"
            "512 x 512 crops, hflip + colour jitter\n5-fold GroupKFold on 50-frame blocks\n"
            "E52b: 60 epochs\nE54 = E50 (60 epochs, bf16) + 10 epochs\nat x1.5 (768 crops, batch 4, lr 5e-5)",
            fontsize=6.3, va="top", color=INK, linespacing=1.4)
    ax.text(20.9, 10.5, "S32 (best submission)\nKaggle public 0.7315\n5-fold leakage-free 0.7651", fontsize=8.2,
            fontweight="bold", color=INK, va="top", linespacing=1.4)
    save(fig, out, "architecture.png")


# ---------------------------------------------------------------- training curves
def training_curves(out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    a.axvspan(60.5, 70.5, color="#fdf0dc", zorder=0)
    a.text(65.5, 0.605, "E54:\nfine-tune\nat x1.5", ha="center", fontsize=6.8, color=INK)
    a.text(30, 0.605, "E50: DPT + DINOv3 ViT-L/16, native size", ha="center", fontsize=6.8, color=INK)
    for k in range(5):
        v50, v54 = col(E50[k], "val_official"), col(E54[k], "val_official")
        e50 = np.arange(1, len(v50) + 1)
        e54 = np.arange(61, 61 + len(v54))
        a.plot(e50, v50, color=C[k], lw=1.3, label=f"fold {k}: {v50.max():.4f} -> {v54.max():.4f}")
        a.plot(np.r_[60, e54], np.r_[v50[-1], v54], color=C[k], lw=1.9)
        a.plot([e54[-1]], [v54[-1]], "o", color=C[k], ms=3.5)
    a.set_xlim(1, 71)
    a.set_ylim(0.59, 0.81)
    a.set_xlabel("Epoch")
    a.set_ylabel("Validation score (official metric, raw)")
    a.set_title("Validation score on each held-out fold", fontsize=8.5, color=INK)
    a.legend(fontsize=6.6, frameon=False, loc="lower right", bbox_to_anchor=(0.86, 0.12),
             title="best E50 -> best E54", title_fontsize=6.6)

    k = 0
    for key, name, c in (("train_loss", "train loss", C[0]), ("val_loss", "validation loss", C[1])):
        v = np.r_[col(E50[k], key), col(E54[k], key)]
        b.plot(np.arange(1, len(v) + 1), v, color=c, lw=1.5, label=name)
    b.axvspan(60.5, 70.5, color="#fdf0dc", zorder=0)
    b.set_xlim(1, 71)
    b.set_xlabel("Epoch")
    b.set_ylabel("CE + 0.5 x Lovasz")
    b.set_title("Fold 0 losses (E50, then E54)", fontsize=8.5, color=INK)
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
    items = [("E50: DPT + ViT-L/16", per_class(E50), "#9AA5B1"), ("E54: E50 fine-tuned at x1.5", per_class(E54), C[0]),
             ("E52b: U-Net + ConvNeXt-S", per_class(E52B), C[2])]
    order = np.argsort(items[1][1])
    x = np.arange(16)
    w = 0.27
    fig, ax = plt.subplots(figsize=(11.0, 3.2))
    for i, (name, v, c) in enumerate(items):
        ax.bar(x + (i - 1) * w, v[order], w, color=c, label=f"{name} (mean {v.mean():.3f})")
    for xi, v in zip(x, items[1][1][order]):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} {CLASS_NAMES[c]}" for c in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Validation IoU per class")
    ax.set_title("Per-class IoU at the best epoch, mean of the five folds (sorted by E54)", fontsize=8.5, color=INK)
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
