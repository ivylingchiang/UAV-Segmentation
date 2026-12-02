"""Figures for the top of README.md: the best submission (S41) and how its models train.

Writes into --out (default dev/figures/readme):
    architecture.png     S41 pipeline: E55 (DPT + DINOv3 ViT-L/16 at x2) and E56L (U-Net + DINOv3 ConvNeXt-S at
                         x1.5) on five folds each, hflip TTA, weighted mean (0.6 / 0.4), class-presence filter
    training_curves.png  ViT-L: E50 (60 epochs), E54 (10 epochs at x1.5), E55 (10 epochs at x2);
                         ConvNeXt-S: E52b (60 epochs), E56L (60 epochs at x1.5); all five folds; ViT-L fold-0 losses
    per_class_iou.png    per-class validation IoU of E50, E54 and E55 at the best epoch, mean of the five folds
    ensemble.png         why S41 beats S39 (E55 alone): E55 mixed with each other member, and the gain per class
                         and per weather condition (out-of-fold, src/analysis/ensemble_pairs.py)

Reads outputs/kaggle/, outputs/lab/ and outputs/gpu5090/ (metrics.csv, pair_analysis.json) only.
Usage (from the repository root):
    python src/analysis/readme_figures.py --out dev/figures/readme
"""
import argparse
import csv
import json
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
E52B = ["outputs/kaggle/v9_c32/outputs/e52b_dinov3_small_enclr01/fold0/metrics.csv"] + \
       [f"{LAB}/e52b_dinov3_small_enclr01/fold{k}/metrics.csv" for k in range(1, 5)]
E56L = [f"outputs/gpu5090/e56l_e52b_hr15_ft60/fold{k}/metrics.csv" for k in range(5)]
PAIRS = "outputs/gpu5090/ensemble_v12all/pair_analysis.json"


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
    vit, cnn, ens = "#e3edfb", "#e4f4ea", "#fdf0dc"
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 27.25)
    ax.set_ylim(0.3, 11.3)
    ax.axis("off")
    h = 2.7
    ya, yb = 7.4, 3.95           # the two model rows
    ma, mb = ya + h / 2, yb + h / 2
    cg = "#2e8b57"               # ConvNeXt branch colour

    # input
    box(ax, 0.1, mb - 0.9, 2.6, ma - mb + 1.8, "Input image",
        "600 x 800 RGB\n\nNormal, Rain,\nSnow, Fallen\n\n(test also has\nFog, Dust)")

    # E55 on five folds
    ax.text(3.2, ya + h + 0.3, "E55 x 5 folds  (DPT + ViT-L; weight 0.6 = 0.12 per fold model)", fontsize=7.6,
            fontweight="bold", color=C[0])
    box(ax, 3.2, ya, 2.7, h, "Upscale x2", "bilinear\n1200 x 1600,\npadded to\n1216 x 1600\n(16 px patch =\n~8 px of original)",
        fc=vit, ec=C[0])
    box(ax, 6.4, ya, 4.0, h, "DINOv3 ViT-L/16", "timm vit_large_patch16_\ndinov3.lvd1689m, 0.3B params\n"
        "24 transformer blocks; tokens\ntaken after blocks 6, 12, 18, 24", fc=vit, ec=C[0])
    box(ax, 10.9, ya, 4.0, h, "DPT decoder", "reassemble tokens to strides\n4 / 8 / 16 / 32\n(256 / 512 / 1024 / 1024 ch)\n"
        "RefineNet-style fusion, 256 ch\nhead -> 16 logits", fc=vit, ec=C[0])
    box(ax, 15.4, ya, 2.8, h, "Back to 600 x 800", "crop padding,\nbilinear resize\nof the logits\n\n+ hflip TTA\n(mean of softmax)",
        fc=vit, ec=C[0])

    # E56L on five folds
    ax.text(3.2, yb + h + 0.3, "E56L x 5 folds  (U-Net + ConvNeXt-S; weight 0.4 = 0.08 per fold model)", fontsize=7.6,
            fontweight="bold", color=cg)
    box(ax, 3.2, yb, 2.7, h, "Upscale x1.5", "bilinear\n900 x 1200,\npadded to\n928 x 1216\n(multiple of 32)",
        fc=cnn, ec=cg)
    box(ax, 6.4, yb, 4.0, h, "DINOv3 ConvNeXt-S", "timm convnext_small.\ndinov3_lvd1689m\n"
        "4 conv stages, strides 4-32\n(96 / 192 / 384 / 768 ch)\nU-Net total 54M params", fc=cnn, ec=cg)
    box(ax, 10.9, yb, 4.0, h, "U-Net decoder", "skip connections from\nevery encoder stage\n"
        "5 upsampling blocks\n(256 -> 16 ch) to full\nresolution, head -> 16 logits", fc=cnn, ec=cg)
    box(ax, 15.4, yb, 2.8, h, "Back to 600 x 800", "crop padding,\nbilinear resize\nof the logits\n\n+ hflip TTA\n(mean of softmax)",
        fc=cnn, ec=cg)

    # averaging and post-processing
    yc, hc = (ma + mb) / 2 - 1.5, 3.0
    box(ax, 18.75, yc, 2.85, hc, "Weighted mean", "of class probabilities\n10 models x 2 views\n(image, hflip)\n= 20 maps\n"
        "weights fitted on OOF\n(0.2 grid)", fc=ens, ec=C[3])
    box(ax, 22.0, yc, 3.15, hc, "Presence filter", "per image and class:\ndrop the class if its area\nor mean probability is\n"
        "below a per-class\nthreshold (fitted on OOF)", fc=ens, ec=C[3])
    box(ax, 25.55, yc, 1.6, hc, "Mask", "argmax\n-> RLE\n-> Kaggle\ncsv", fc=ens, ec=C[3])

    for m, c in ((ma, C[0]), (mb, cg)):
        arrow(ax, (2.7, m), (3.2, m), color=c)
        for x0, x1 in ((5.9, 6.4), (10.4, 10.9), (14.9, 15.4)):
            arrow(ax, (x0, m), (x1, m), color=c)
    arrow(ax, (18.2, ma), (18.75, yc + hc - 0.5), color=C[0])
    arrow(ax, (18.2, mb), (18.75, yc + 0.5), color=cg)
    for x0, x1 in ((21.6, 22.0), (25.15, 25.55)):
        arrow(ax, (x0, yc + hc / 2), (x1, yc + hc / 2))

    # training note and scores
    ax.text(3.2, 3.35, "Training (per fold; each stage starts from the previous checkpoint of the same fold)", fontsize=7.0,
            fontweight="bold", color=INK)
    ax.text(3.2, 2.95, "E55:  E50 60 epochs at native size, 512 crops, batch 8, lr 3e-4 (RTX A5000)\n"
            "         -> E54 10 epochs at x1.5, 768 crops, batch 4, lr 5e-5 (RTX A5000)\n"
            "         -> E55 10 epochs at x2, 1024 crops, batch 4, lr 2.5e-5 (RTX 5090)\n"
            "E56L: E52b 60 epochs at native size, 512 crops, batch 8, lr 3e-4 (Kaggle T4 / RTX A5000)\n"
            "         -> E56L 60 epochs at x1.5, 768 crops, batch 8, lr 1e-4 (RTX 5090)",
            fontsize=6.5, va="top", color=INK, linespacing=1.5)
    ax.text(15.4, 2.95, "loss: CE + 0.5 x per-image Lovasz (all classes)\nAdamW, cosine, EMA 0.999, grad clip 1.0\n"
            "hflip + colour jitter; encoder lr x0.1\n5-fold GroupKFold on 50-frame blocks",
            fontsize=6.5, va="top", color=INK, linespacing=1.5)
    ax.text(22.0, 2.95, "S41 (best submission)\nKaggle public 0.7517\n5-fold leakage-free 0.7875\n(S39, E55 only: 0.7486 / 0.7811)",
            fontsize=8.2, fontweight="bold", color=INK, va="top", linespacing=1.4)
    save(fig, out, "architecture.png")


# ---------------------------------------------------------------- training curves
def training_curves(out):
    fig, (a, m, b) = plt.subplots(1, 3, figsize=(16.0, 3.7), gridspec_kw={"width_ratios": [1.35, 1.35, 1]})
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
    a.set_title("ViT-L member: validation score on each held-out fold", fontsize=8.5, color=INK)
    a.legend(fontsize=6.4, frameon=False, loc="lower right", bbox_to_anchor=(0.80, 0.10),
             title="best E50 -> best E54 -> best E55", title_fontsize=6.4)

    m.axvspan(60.5, 120.5, color=s54, zorder=0)
    m.text(90.5, 0.605, "E56L: 60 epochs at x1.5", ha="center", fontsize=6.8, color=INK)
    m.text(32, 0.605, "E52b: U-Net + ConvNeXt-S, native size", ha="center", fontsize=6.8, color=INK)
    for k in range(5):
        v52, v56 = col(E52B[k], "val_official"), col(E56L[k], "val_official")
        e52 = np.arange(1, len(v52) + 1)
        e56 = np.arange(61, 61 + len(v56))
        m.plot(e52, v52, color=C[k], lw=1.3, label=f"fold {k}: {v52.max():.4f} -> {v56.max():.4f}")
        m.plot(np.r_[60, e56], np.r_[v52[-1], v56], color=C[k], lw=1.9)
        m.plot([e56[-1]], [v56[-1]], "o", color=C[k], ms=3.5)
    m.set_xlim(1, 121)
    m.set_ylim(0.59, 0.83)
    m.set_xlabel("Epoch")
    m.set_title("ConvNeXt-S member: validation score on each held-out fold", fontsize=8.5, color=INK)
    m.legend(fontsize=6.4, frameon=False, loc="lower right", bbox_to_anchor=(0.98, 0.10),
             title="best E52b -> best E56L", title_fontsize=6.4)

    k = 0
    for key, name, c in (("train_loss", "train loss", C[0]), ("val_loss", "validation loss", C[1])):
        v = np.r_[col(E50[k], key), col(E54[k], key), col(E55[k], key)]
        b.plot(np.arange(1, len(v) + 1), v, color=c, lw=1.5, label=name)
    b.set_xlim(1, 81)
    b.set_xlabel("Epoch")
    b.set_ylabel("CE + 0.5 x Lovasz")
    b.set_title("ViT-L member: fold 0 losses (E50, E54, E55)", fontsize=8.5, color=INK)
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


# ---------------------------------------------------------------- ensemble (S39 -> S41)
def ensemble(out):
    p = json.load(open(PAIRS))
    label = {"E56": "E56L: U-Net + ConvNeXt-S, x1.5", "E57": "E57: U-Net + ConvNeXt-L, native",
             "E52b": "E52b: U-Net + ConvNeXt-S, native", "E55x15": "E55 run at x1.5 instead of x2"}
    colour = {"E56": "#2e8b57", "E57": C[1], "E52b": "#9AA5B1", "E55x15": C[3]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16.0, 3.7), gridspec_kw={"width_ratios": [1.0, 1.6, 0.75]})

    for name in ("E56", "E57", "E52b", "E55x15"):
        rows = p["sweeps"][name]
        x = [r["partner_weight"] for r in rows]
        y = [r["filtered"] for r in rows]
        a.plot(x, y, "o-", color=colour[name], lw=1.5, ms=3.5, label=f"{label[name]} (alone {p['single'][name]['filtered']:.4f})")
    s39 = p["single"]["E55"]["filtered"]
    s41 = next(r["filtered"] for r in p["sweeps"]["E56"] if abs(r["partner_weight"] - 0.4) < 1e-6)
    a.axhline(s39, color=MUTED, lw=0.8, ls=":")
    a.text(1.0, s39 + 0.0008, f"S39: E55 alone {s39:.4f}", ha="right", fontsize=6.6, color=INK)
    a.annotate(f"S41: 0.6 E55 + 0.4 E56L\n{s41:.4f}", (0.4, s41), (0.47, s41 + 0.0015), fontsize=6.6, color=INK,
               arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7})
    a.set_xlim(-0.03, 1.03)
    a.set_ylim(0.725, 0.795)
    a.set_xlabel("Weight of the second member (E55 gets the rest)")
    a.set_ylabel("Out-of-fold score (filtered)")
    a.set_title("E55 mixed with one other member", fontsize=8.5, color=INK)
    a.legend(fontsize=6.2, frameon=False, loc="lower left")

    rows = sorted(p["per_class"], key=lambda r: -(r["gain_present"] + r["gain_absent"]))
    x = np.arange(len(rows))
    pres = np.array([r["gain_present"] for r in rows]) * 1e3
    absn = np.array([r["gain_absent"] for r in rows]) * 1e3
    b.bar(x, pres, 0.6, color=C[0], label="images where the class is present (better segmentation)")
    b.bar(x, absn, 0.6, bottom=np.where(absn * pres > 0, pres, 0), color=C[3],
          label="images where the class is absent (fewer / more false positives)")
    b.axhline(0, color=MUTED, lw=0.7)
    b.set_xticks(x)
    b.set_xticklabels([f"{r['class']} {r['name']}" for r in rows], rotation=35, ha="right", fontsize=7)
    b.set_ylabel("Change of the class term (x 0.001)")
    g = p["gain"]
    b.set_title(f"S41 - S39 per class: total {g['total']:+.4f} = {g['present_classes']:+.4f} (present) "
                f"{g['absent_classes']:+.4f} (absent)", fontsize=8.5, color=INK)
    b.legend(fontsize=6.6, frameon=False, loc="upper right")

    w = p["weather"]
    names = list(w)
    xw = np.arange(len(names))
    for i, (key, lab, col_) in enumerate((("e56l", "E56L alone", "#2e8b57"), ("e55", "E55 alone (S39)", "#8FB8EA"),
                                         ("s41", "S41", C[0]))):
        c.bar(xw + (i - 1) * 0.27, [w[n][key] for n in names], 0.27, color=col_, label=lab)
    for xi, n in zip(xw, names):
        c.text(xi + 0.27, w[n]["s41"] + 0.002, f"{w[n]['s41'] - w[n]['e55']:+.4f}", ha="center", fontsize=6, color=INK)
    c.set_xticks(xw)
    c.set_xticklabels(names, fontsize=7.5)
    c.set_ylim(0.70, 0.82)
    c.set_title("Per weather (gain of S41 over S39)", fontsize=8.5, color=INK)
    c.legend(fontsize=6.4, frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    save(fig, out, "ensemble.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dev/figures/readme")
    out = Path(ap.parse_args().out)
    architecture(out)
    training_curves(out)
    per_class_iou(out)
    ensemble(out)


if __name__ == "__main__":
    main()
