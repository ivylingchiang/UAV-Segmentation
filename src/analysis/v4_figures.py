"""Figures for the v4 inputs (dev/e04_implementation.md §10.2): degraded-image selection, FDA
samples, pseudo-label samples and statistics, and the curriculum schedules.

Usage:
    python src/analysis/v4_figures.py --data datasets/UAV_dataset --degraded configs/v4/degraded_test.json \
        --pseudo assets/pseudo_e08a_f0 --fig dev/figures/e04
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config
from src.constants import CLASS_NAMES, NUM_TRAIN
from src.data.degradation import degradation_score, load_degraded
from src.data.fda import fda_transfer, low_freq_amplitude
from src.data.sampler import interp
from src.utils.plots import PALETTE, colorize


def read(root, split, i):
    return cv2.cvtColor(cv2.imread(f"{root}/{split}/imgs/{i}.png"), cv2.COLOR_BGR2RGB)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fig_selection(root, sel, out):
    train = np.array([degradation_score(read(root, "train", i)) for i in range(0, NUM_TRAIN, 4)])
    test = np.array([degradation_score(read(root, "test", i)) for i in range(4000, 5000)])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bins = np.linspace(0.05, 0.5, 60)
    ax.hist(train, bins, alpha=0.6, color="#9AA5B1", label="train (every 4th image)", density=True)
    ax.hist(test, bins, alpha=0.6, color="#4C72B0", label="test (1000 images)", density=True)
    ax.axvline(sel["threshold"], color="#C44E52", ls="--",
               label=f"threshold = train p{sel['train_percentile']:g} ({sel['threshold']:.3f}); {len(sel['ids'])} test images below")
    ax.set_xlabel("Global contrast (RGB std, 160x120 thumbnail)")
    ax.set_ylabel("Density")
    ax.set_title("Degraded test images are selected by contrast only (threshold from the training set)")
    ax.legend(fontsize=8)
    save(fig, out)


def fig_fda(root, sel, out, src_index=70):
    src = read(root, "train", src_index).astype(np.float32) / 255
    ids = sel["ids"]
    donors = [ids[len(ids) // 6], ids[len(ids) // 2], ids[-5]]          # mild, middle, dense
    betas = (0.004, 0.008, 0.012)
    fig, axes = plt.subplots(len(donors), len(betas) + 2, figsize=(17, 2.9 * len(donors)))
    for r, d in enumerate(donors):
        don = read(root, "test", d).astype(np.float32) / 255
        amp = low_freq_amplitude(don, max(betas))
        tiles = [src] + [fda_transfer(src, amp, b) for b in betas] + [don]
        titles = ["Train image"] + [f"FDA beta={b}" for b in betas] + [f"Donor (test, contrast {degradation_score((don * 255).astype(np.uint8)):.3f})"]
        for c, (tile, title) in enumerate(zip(tiles, titles)):
            axes[r, c].imshow(np.clip(tile, 0, 1))
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            axes[r, c].set_title(title, fontsize=9)
    fig.suptitle("FDA: low-frequency appearance of real degraded test images transferred to a labelled train image")
    save(fig, out)


def fig_pseudo(root, sel, pseudo_dir, out):
    ids = sel["ids"]
    picks = [ids[len(ids) // 6], ids[len(ids) // 2], ids[-5]]
    fig, axes = plt.subplots(len(picks), 2, figsize=(10, 3.6 * len(picks)))
    for r, i in enumerate(picks):
        lab = cv2.imread(str(Path(pseudo_dir) / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        vis = colorize(np.where(lab == 255, 0, lab)).copy()
        vis[lab == 255] = (128, 128, 128)
        axes[r, 0].imshow(read(root, "test", i))
        axes[r, 0].set_title(f"Degraded test image (contrast {degradation_score(read(root, 'test', i)):.3f})", fontsize=9)
        axes[r, 1].imshow(vis)
        axes[r, 1].set_title(f"Pseudo-label (grey = ignored, {np.mean(lab == 255):.0%} of pixels)", fontsize=9)
        for a in axes[r]:
            a.set_xticks([]), a.set_yticks([])
    fig.suptitle("Pseudo-labels from the fold-0 EfficientNet-B4 model + hflip, class-wise confidence thresholds")
    save(fig, out)


def fig_pseudo_stats(pseudo_dir, out):
    s = json.loads((Path(pseudo_dir) / "summary.json").read_text())
    tau = [s["tau"][n] for n in CLASS_NAMES]
    pix = np.array([s["class_pixels"][n] for n in CLASS_NAMES], float)
    fig, axes = plt.subplots(1, 2, figsize=(15, 3.8))
    x = np.arange(len(CLASS_NAMES))
    axes[0].bar(x, tau, color=PALETTE / 255, edgecolor="black")
    axes[0].set_ylim(0.5, 1.02)
    axes[0].set_title("Class-wise confidence threshold (median of predicted pixels, min 0.6)")
    axes[1].bar(x, pix / pix.sum(), color=PALETTE / 255, edgecolor="black")
    axes[1].set_yscale("log")
    axes[1].set_title(f"Share of kept pseudo-label pixels (mean kept fraction {s['kept_fraction_mean']:.2f})")
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=8)
        a.grid(axis="y", alpha=0.3)
    save(fig, out)


def fig_curriculum(configs, out):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t = np.linspace(0, 10, 201)
    for name, path in configs.items():
        cfg = load_config(path)
        w, pc = cfg.augment.get("weather") or {}, cfg.get("pseudo")
        if pc:
            ax.plot(t, [interp(pc.share_schedule, v) for v in t], label=f"{name}: pseudo-label share")
            ax.plot(t, [interp(pc.difficulty_schedule, v) for v in t], ls=":", label=f"{name}: share of degraded images in use (mild first)")
        elif w.get("p_schedule"):
            ax.plot(t, [interp(w.p_schedule, v) for v in t], label=f"{name}: degraded share")
    ax.set_xlabel("Fine-tuning epoch")
    ax.set_ylabel("Fraction")
    ax.set_title("Curriculum: clean first, degraded share and difficulty increase over fine-tuning")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/UAV_dataset")
    ap.add_argument("--degraded", default="configs/v4/degraded_test.json")
    ap.add_argument("--pseudo", default="assets/pseudo_e08a_f0")
    ap.add_argument("--fig", default="dev/figures/e04")
    args = ap.parse_args()
    fig_dir = Path(args.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sel = load_degraded(args.degraded)
    fig_selection(args.data, sel, fig_dir / "degraded_selection.png")
    fig_fda(args.data, sel, fig_dir / "fda_samples.png")
    fig_pseudo(args.data, sel, args.pseudo, fig_dir / "pseudo_samples.png")
    fig_pseudo_stats(args.pseudo, fig_dir / "pseudo_stats.png")
    fig_curriculum({"Synthetic weather": "configs/v4/e21_curriculum_synth.yaml", "FDA": "configs/v4/e27_fda.yaml",
                    "Pseudo-labels": "configs/v4/e42_pseudo.yaml"}, fig_dir / "curriculum.png")


if __name__ == "__main__":
    main()
