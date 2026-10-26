"""Exploratory data analysis for the UAV segmentation dataset.

Computes dataset statistics and writes all figures used by dev/01_dataset.md.

Usage:
    python src/eda/dataset_eda.py --data datasets/UAV_dataset --out dev/figures/dataset
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, so `src` is importable
from src.constants import CLASS_NAMES, H, NUM_CLASSES, W, WEATHER_BLOCKS  # noqa: E402
from src.utils.metric import official_score  # noqa: E402
from src.utils.plots import PALETTE  # noqa: E402
from src.utils.rle import rle_decode, rle_encode  # noqa: E402

# Weather blocks determined from file-name ranges (see dev/01_dataset.md).
TRAIN_WEATHER = [(name, a, b) for name, (a, b) in WEATHER_BLOCKS.items()]
TEST_BLOCKS = [("Seen weather", 4000, 4800), ("Fog", 4800, 4900), ("Dust", 4900, 5000)]
WEATHER_COLORS = {"Normal": "#4C72B0", "Rain": "#55A868", "Snow": "#8172B2", "Fallen": "#C44E52",
                  "Seen weather": "#937860", "Fog": "#64B5CD", "Dust": "#CCB974"}


def read_img(root, split, i):
    return cv2.cvtColor(cv2.imread(f"{root}/{split}/imgs/{i}.png"), cv2.COLOR_BGR2RGB)


def read_mask(root, i):
    return cv2.imread(f"{root}/train/masks/{i}.png", cv2.IMREAD_GRAYSCALE)


def colorize(mask):
    return PALETTE[mask]


def weather_of(i):
    for name, a, b in TRAIN_WEATHER + TEST_BLOCKS:
        if a <= i < b:
            return name
    raise ValueError(i)


def savefig(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Statistics over all training masks
# ----------------------------------------------------------------------------
def mask_statistics(root):
    """One pass over the 4000 masks: pixel counts, presence, spatial priors,
    connected components, boundary density and co-occurrence."""
    n = 4000
    pix = np.zeros((n, NUM_CLASSES), np.int64)
    spatial = np.zeros((NUM_CLASSES, H // 10, W // 10), np.float64)
    boundary = np.zeros(n)
    cc_areas = [[] for _ in range(NUM_CLASSES)]
    for i in range(n):
        m = read_mask(root, i)
        pix[i] = np.bincount(m.ravel(), minlength=NUM_CLASSES)
        small = cv2.resize(m, (W // 10, H // 10), interpolation=cv2.INTER_NEAREST)
        for c in np.nonzero(pix[i])[0]:
            spatial[c] += small == c
            k, _, st, _ = cv2.connectedComponentsWithStats((m == c).astype(np.uint8), connectivity=8)
            cc_areas[c].extend(st[1:, cv2.CC_STAT_AREA].tolist())
        diff = (m[1:, :] != m[:-1, :])[:, :-1] | (m[:, 1:] != m[:, :-1])[:-1, :]
        boundary[i] = diff.mean()
    return pix, spatial, boundary, cc_areas


def adjacency_agreement(root, max_gap=200, n_anchor=300, seed=0):
    """Pixel agreement between mask i and mask i+gap, averaged over random anchors."""
    rng = np.random.default_rng(seed)
    gaps = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200]
    gaps = [g for g in gaps if g <= max_gap]
    anchors = rng.choice(1000 - max_gap, n_anchor, replace=False)
    blocks = rng.integers(0, 4, n_anchor) * 1000
    small = lambda i: cv2.resize(read_mask(root, i), (200, 150), interpolation=cv2.INTER_NEAREST)
    res = {}
    for g in gaps:
        res[g] = float(np.mean([(small(a + b) == small(a + b + g)).mean() for a, b in zip(anchors, blocks)]))
    rand = float(np.mean([(small(a) == small(b)).mean()
                          for a, b in zip(rng.integers(0, 4000, n_anchor), rng.integers(0, 4000, n_anchor))]))
    return res, rand


def image_color_stats(root, split, ids):
    """Brightness, contrast (RGB std), saturation and blue-red shift on 160x120 thumbnails."""
    out = np.zeros((len(ids), 4))
    for k, i in enumerate(ids):
        a = cv2.resize(read_img(root, split, i), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        hsv = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255
        out[k] = [a.mean(), a.std(), hsv[..., 1].mean(), a[..., 2].mean() - a[..., 0].mean()]
    return out


# ----------------------------------------------------------------------------
# Metric experiments (official_score / rle_* come from src.utils)
# ----------------------------------------------------------------------------

def metric_experiments(root, pix, spatial, seed=0):
    """Score trivial predictors on a held-out set to understand the metric.
    Priors are estimated from images 0-799 of each weather block, evaluated on 800-999."""
    rng = np.random.default_rng(seed)
    train_ids = [b + i for b in (0, 1000, 2000, 3000) for i in range(800)]
    val_ids = [b + i for b in (0, 1000, 2000, 3000) for i in range(800, 1000)]
    # Spatial prior from the training part only (recomputed at 1/10 resolution).
    prior = np.zeros((NUM_CLASSES, H // 10, W // 10))
    for i in train_ids:
        small = cv2.resize(read_mask(root, i), (W // 10, H // 10), interpolation=cv2.INTER_NEAREST)
        prior += np.eye(NUM_CLASSES)[small].transpose(2, 0, 1)
    prior_map = cv2.resize(prior.argmax(0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    present_rate = (pix[train_ids] > 0).mean(0)

    res = {k: [] for k in ["all_sky", "spatial_prior", "oracle_presence_prior",
                           "gt_1px_noise", "gt_50px_blob", "gt_drop_smallest", "gt_erode_2px"]}
    for i in val_ids:
        g = read_mask(root, i)
        res["all_sky"].append(official_score(np.zeros_like(g), g))
        res["spatial_prior"].append(official_score(prior_map, g))
        # Spatial prior restricted to classes that really exist in the image (presence oracle).
        present = np.unique(g)
        restricted = np.where(np.isin(prior_map, present), prior_map, -1)
        if (restricted < 0).any():
            fill = present[np.argmax(pix[i][present])]
            restricted[restricted < 0] = fill
        res["oracle_presence_prior"].append(official_score(restricted.astype(np.uint8), g))
        # Perfect prediction plus one wrong pixel of an absent class.
        absent = np.setdiff1d(np.arange(NUM_CLASSES), present)
        noisy = g.copy()
        if len(absent):
            noisy[rng.integers(H), rng.integers(W)] = rng.choice(absent)
        res["gt_1px_noise"].append(official_score(noisy, g))
        # Perfect prediction plus a 50-pixel blob of an absent class.
        blob = g.copy()
        if len(absent):
            y, x = rng.integers(H - 8), rng.integers(W - 8)
            blob[y:y + 7, x:x + 7] = rng.choice(absent)
        res["gt_50px_blob"].append(official_score(blob, g))
        # Perfect prediction but the smallest present class is missed entirely.
        miss = g.copy()
        if len(present) > 1:
            smallest = present[np.argmin(pix[i][present])]
            others = present[present != smallest]
            miss[miss == smallest] = others[np.argmax(pix[i][others])]
        res["gt_drop_smallest"].append(official_score(miss, g))
        # Boundary error: every class region eroded by 2 px, eroded pixels given the dominant class.
        er = np.full_like(g, 255)
        for c in present:
            keep = cv2.erode((g == c).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            er[keep] = c
        er[er == 255] = present[np.argmax(pix[i][present])]
        res["gt_erode_2px"].append(official_score(er, g))
        # Smooth output: GT after a k x k majority (mode) filter.
        for k in (3, 5):
            res.setdefault(f"gt_mode_{k}x{k}", []).append(official_score(mode_filter(g, k), g))
        # Resolution loss: GT downsampled (nearest) and upsampled back to 800x600.
        for s in (0.75, 0.5, 0.25):
            small = cv2.resize(g, (int(W * s), int(H * s)), interpolation=cv2.INTER_NEAREST)
            up = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
            res.setdefault(f"gt_resize_{int(W * s)}x{int(H * s)}", []).append(official_score(up, g))
    summary = {k: float(np.mean(v)) for k, v in res.items()}
    summary["present_rate_from_train"] = present_rate.tolist()
    return summary


def mode_filter(mask, k):
    """Majority vote over a k x k window (per-class box filter, then argmax)."""
    votes = np.stack([cv2.blur((mask == c).astype(np.float32), (k, k)) for c in range(NUM_CLASSES)])
    return votes.argmax(0).astype(np.uint8)


def fragment_counts(root, step=10):
    """Connected components per image (all classes) and how many are <= 4 px, per weather block."""
    out = {}
    for name, a, b in TRAIN_WEATHER:
        rows = []
        for i in range(a, b, step):
            m = read_mask(root, i)
            n = tiny = 0
            for c in np.unique(m):
                _, _, st, _ = cv2.connectedComponentsWithStats((m == c).astype(np.uint8), connectivity=8)
                area = st[1:, cv2.CC_STAT_AREA]
                n += len(area); tiny += int((area <= 4).sum())
            rows.append((n, tiny))
        rows = np.array(rows)
        out[name] = {"components_median": float(np.median(rows[:, 0])), "tiny_le4px_median": float(np.median(rows[:, 1]))}
    return out


def rle_roundtrip_check(root, n=50):
    ok = True
    for i in range(n):
        g = read_mask(root, i)
        for c in range(NUM_CLASSES):
            b = (g == c).astype(np.uint8)
            rle = rle_encode(b) if b.any() else "none"
            ok &= np.array_equal(rle_decode(rle), b)
    return bool(ok)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_class_legend(out):
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for c in range(NUM_CLASSES):
        r, col = divmod(c, 4)
        ax.add_patch(plt.Rectangle((col * 2, -r), 0.35, 0.7, color=PALETTE[c] / 255))
        ax.text(col * 2 + 0.45, -r + 0.35, f"{c}: {CLASS_NAMES[c]}", va="center", fontsize=10)
    ax.set_xlim(0, 8); ax.set_ylim(-3.2, 0.9); ax.axis("off")
    ax.set_title("Class palette used in all color-coded masks", fontsize=11)
    savefig(fig, out, "class_legend.png")


def fig_class_gallery(root, out, pix):
    """For each class: one example image with the class highlighted."""
    fig, axes = plt.subplots(4, 4, figsize=(16, 9.6))
    share = pix / pix.sum(1, keepdims=True)
    for c, ax in enumerate(axes.ravel()):
        cand = np.where((share[:, c] > 0.03) & (share[:, c] < 0.6))[0]
        i = cand[len(cand) // 2] if len(cand) else int(np.argmax(share[:, c]))
        img, m = read_img(root, "train", i), read_mask(root, i)
        vis = (img * 0.35).astype(np.uint8)
        sel = m == c
        vis[sel] = (0.45 * img[sel] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
        ax.imshow(np.hstack([img, vis])); ax.axis("off")
        ax.set_title(f"class {c}: {CLASS_NAMES[c]}  (img {i})", fontsize=10)
    fig.suptitle("Per-class examples: original (left) and class highlighted in red (right)", fontsize=13)
    fig.tight_layout()
    savefig(fig, out, "class_gallery.png")


def fig_sample_grid(root, out):
    picks = [120, 1340, 2410, 3560]
    fig, axes = plt.subplots(4, 3, figsize=(12, 9.4))
    for r, i in enumerate(picks):
        img, m = read_img(root, "train", i), read_mask(root, i)
        overlay = (0.55 * img + 0.45 * colorize(m)).astype(np.uint8)
        for c, (a, t) in enumerate(zip([img, colorize(m), overlay], ["Image", "Mask (color-coded)", "Overlay"])):
            axes[r, c].imshow(a); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(t, fontsize=12)
        axes[r, 0].text(-30, 300, f"{weather_of(i)}\n(img {i})", ha="right", va="center", fontsize=11)
    fig.suptitle("Training samples for each weather condition", fontsize=13)
    fig.tight_layout()
    savefig(fig, out, "sample_grid.png")


def fig_test_samples(root, out):
    picks = [4050, 4300, 4500, 4700, 4810, 4850, 4910, 4960]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.4))
    for ax, i in zip(axes.ravel(), picks):
        ax.imshow(read_img(root, "test", i)); ax.axis("off")
        ax.set_title(f"test {i}  ({weather_of(i)})", fontsize=11)
    fig.suptitle("Test samples: seen weather (top) vs. unseen Fog and Dust (bottom)", fontsize=13)
    fig.tight_layout(h_pad=2.5)
    savefig(fig, out, "test_samples.png")


def fig_class_distribution(out, pix):
    share = pix.sum(0) / pix.sum() * 100
    freq = (pix > 0).mean(0) * 100
    x = np.arange(NUM_CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6))
    axes[0].bar(x, share, color=PALETTE / 255, edgecolor="black", linewidth=0.5)
    axes[0].set_yscale("log"); axes[0].set_ylabel("Pixel share (%)")
    axes[0].set_title("Pixel share per class (log scale)")
    for k, v in enumerate(share):
        axes[0].text(k, v * 1.1, f"{v:.2f}", ha="center", fontsize=7)
    axes[1].bar(x, freq, color=PALETTE / 255, edgecolor="black", linewidth=0.5)
    axes[1].set_ylabel("Images containing the class (%)"); axes[1].set_ylim(0, 105)
    axes[1].set_title("Image frequency per class")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([f"{c} {CLASS_NAMES[c]}" for c in x], rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    savefig(fig, out, "class_distribution.png")


def fig_class_by_weather(out, pix):
    rows, freq_rows = [], []
    for name, a, b in TRAIN_WEATHER:
        rows.append(pix[a:b].sum(0) / pix[a:b].sum() * 100)
        freq_rows.append((pix[a:b] > 0).mean(0) * 100)
    fig, axes = plt.subplots(2, 1, figsize=(14, 5.8))
    for ax, data, title, fmt in [(axes[0], np.array(rows), "Pixel share (%) by weather", "{:.1f}"),
                                 (axes[1], np.array(freq_rows), "Image frequency (%) by weather", "{:.0f}")]:
        im = ax.imshow(data, cmap="viridis", aspect="auto")
        ax.set_yticks(range(4)); ax.set_yticklabels([w[0] for w in TRAIN_WEATHER])
        ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels([f"{c} {CLASS_NAMES[c]}" for c in range(NUM_CLASSES)],
                                                             rotation=35, ha="right", fontsize=8)
        for r in range(4):
            for c in range(NUM_CLASSES):
                ax.text(c, r, fmt.format(data[r, c]), ha="center", va="center", fontsize=7,
                        color="white" if data[r, c] < data.max() * 0.6 else "black")
        ax.set_title(title); fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    savefig(fig, out, "class_by_weather.png")


def fig_classes_per_image(out, pix):
    n = (pix > 0).sum(1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(n, bins=np.arange(1.5, 17.5), color="#4C72B0", edgecolor="black")
    ax.axvline(n.mean(), color="red", ls="--", label=f"mean = {n.mean():.2f}")
    ax.set_xlabel("Number of classes present in an image"); ax.set_ylabel("Images")
    ax.set_title("Classes per training image"); ax.legend()
    savefig(fig, out, "classes_per_image.png")


def fig_spatial_prior(out, spatial):
    fig, axes = plt.subplots(4, 4, figsize=(13, 8.4))
    for c, ax in enumerate(axes.ravel()):
        ax.imshow(spatial[c] / 4000, cmap="magma", vmin=0)
        ax.set_title(f"{c}: {CLASS_NAMES[c]}", fontsize=10); ax.axis("off")
    fig.suptitle("Spatial prior: fraction of images in which each pixel belongs to the class", fontsize=13)
    fig.tight_layout()
    savefig(fig, out, "spatial_prior.png")


def fig_cooccurrence(out, pix):
    p = (pix > 0).astype(float)
    co = p.T @ p / p.sum(0)[:, None]          # P(column present | row present)
    fig, ax = plt.subplots(figsize=(8.4, 7))
    im = ax.imshow(co, cmap="Blues", vmin=0, vmax=1)
    names = [f"{c} {CLASS_NAMES[c]}" for c in range(NUM_CLASSES)]
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(names, fontsize=8)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            ax.text(c, r, f"{co[r, c]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if co[r, c] > 0.6 else "black")
    ax.set_xlabel("Class B"); ax.set_ylabel("Class A")
    ax.set_title("Co-occurrence: P(B present | A present)")
    fig.colorbar(im, fraction=0.046)
    savefig(fig, out, "cooccurrence.png")


def fig_component_size(out, cc_areas):
    fig, ax = plt.subplots(figsize=(14, 4.4))
    data = [np.log10(np.maximum(a, 1)) for a in cc_areas]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], PALETTE / 255):
        patch.set_facecolor(col)
    ax.set_xticks(range(1, NUM_CLASSES + 1))
    ax.set_xticklabels([f"{c} {CLASS_NAMES[c]}" for c in range(NUM_CLASSES)], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("log10(component area in pixels)")
    ax.axhline(np.log10(50), color="red", ls="--", lw=1, label="50 px")
    ax.set_title("Connected-component size per class (8-connectivity, all training masks)")
    ax.legend()
    savefig(fig, out, "component_size.png")


def fig_boundary_hist(out, boundary):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(boundary * 100, bins=50, color="#55A868", edgecolor="black")
    q = np.percentile(boundary * 100, 80)
    ax.axvline(q, color="red", ls="--", label=f"80th percentile = {q:.2f}%")
    ax.set_xlabel("Boundary pixels (% of image)"); ax.set_ylabel("Images")
    ax.set_title("Boundary density per training image"); ax.legend()
    savefig(fig, out, "boundary_density.png")


def fig_adjacency(out, agree, rand):
    gaps = list(agree)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(gaps, [agree[g] for g in gaps], "o-", label="mask(i) vs mask(i+gap)")
    ax.axhline(rand, color="red", ls="--", label=f"random pairs = {rand:.3f}")
    ax.set_xscale("log"); ax.set_xlabel("Index gap"); ax.set_ylabel("Pixel agreement")
    ax.set_title("Temporal correlation between consecutive file names"); ax.legend()
    savefig(fig, out, "adjacency_agreement.png")


def fig_color_stats(out, stats, groups):
    names = ["Brightness", "Contrast (RGB std)", "Saturation", "Blue - Red"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for k, ax in enumerate(axes):
        data = [stats[g][:, k] for g in groups]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(WEATHER_COLORS[g])
        ax.set_xticks(range(1, len(groups) + 1)); ax.set_xticklabels(groups, rotation=35, ha="right")
        ax.set_title(names[k])
    fig.suptitle("Image color statistics: training weather blocks vs. test blocks", fontsize=13)
    fig.tight_layout()
    savefig(fig, out, "color_stats.png")


def fig_mask_zoom(root, out):
    """Zoom into the region with the densest label boundaries of a few images."""
    picks = [120, 1340, 2410, 3560]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.6))
    for col, i in enumerate(picks):
        img, m = read_img(root, "train", i), read_mask(root, i)
        edge = np.zeros(m.shape, np.float32)
        edge[:-1, :] += m[1:, :] != m[:-1, :]
        edge[:, :-1] += m[:, 1:] != m[:, :-1]
        dens = cv2.blur(edge, (160, 120))
        y, x = np.unravel_index(np.argmax(dens[60:-60, 80:-80]), (H - 120, W - 160))
        y0, x0 = y, x  # top-left of a 160x120 window
        axes[0, col].imshow(img[y0:y0 + 120, x0:x0 + 160], interpolation="nearest")
        axes[1, col].imshow(colorize(m[y0:y0 + 120, x0:x0 + 160]), interpolation="nearest")
        axes[0, col].set_title(f"{weather_of(i)} (img {i}), crop 160x120", fontsize=10)
        for r in range(2):
            axes[r, col].axis("off")
    axes[0, 0].text(-12, 60, "Image", rotation=90, va="center", ha="right", fontsize=11)
    axes[1, 0].text(-12, 60, "Mask", rotation=90, va="center", ha="right", fontsize=11)
    fig.suptitle("Zoomed crops (densest label boundaries): masks contain many 1-4 px fragments", fontsize=13)
    fig.tight_layout()
    savefig(fig, out, "mask_zoom.png")


def fig_metric_experiments(out, summary):
    keys = ["all_sky", "spatial_prior", "oracle_presence_prior", "gt_drop_smallest",
            "gt_50px_blob", "gt_1px_noise"]
    labels = ["All 'sky/bg'", "Spatial prior", "Spatial prior +\npresence oracle", "GT, smallest\nclass missed",
              "GT + 50-px blob\nof absent class", "GT + 1 wrong px\nof absent class"]
    vals = [summary[k] for k in keys]
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(range(len(keys)), vals, color=["#999999"] * 3 + ["#4C72B0"] * 3, edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Official score")
    ax.set_title("Trivial baselines (gray) and presence errors on a perfect prediction (blue)")
    savefig(fig, out, "metric_experiments.png")


def fig_resolution_ceiling(out, summary):
    keys = ["gt_resize_600x450", "gt_resize_400x300", "gt_resize_200x150", "gt_mode_3x3", "gt_mode_5x5",
            "gt_erode_2px"]
    labels = ["Resize\n600x450", "Resize\n400x300", "Resize\n200x150", "Mode filter\n3x3", "Mode filter\n5x5",
              "Erode\n2 px"]
    vals = [summary[k] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(range(len(keys)), vals, color=["#55A868"] * 3 + ["#8172B2"] * 2 + ["#C44E52"], edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Official score")
    ax.set_title("Upper bound when the ground truth itself is resized, smoothed or eroded")
    savefig(fig, out, "resolution_ceiling.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/UAV_dataset")
    ap.add_argument("--out", default="dev/figures/dataset")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("Mask statistics ...")
    pix, spatial, boundary, cc_areas = mask_statistics(args.data)
    print("Adjacency agreement ...")
    agree, rand = adjacency_agreement(args.data)
    print("Color statistics ...")
    groups = {name: image_color_stats(args.data, "train", range(a, b)) for name, a, b in TRAIN_WEATHER}
    groups.update({name: image_color_stats(args.data, "test", range(a, b)) for name, a, b in TEST_BLOCKS})
    print("Metric experiments ...")
    metric = metric_experiments(args.data, pix, spatial)
    rle_ok = rle_roundtrip_check(args.data)
    fragments = fragment_counts(args.data)

    print("Figures ...")
    fig_class_legend(args.out)
    fig_class_gallery(args.data, args.out, pix)
    fig_sample_grid(args.data, args.out)
    fig_test_samples(args.data, args.out)
    fig_class_distribution(args.out, pix)
    fig_class_by_weather(args.out, pix)
    fig_classes_per_image(args.out, pix)
    fig_spatial_prior(args.out, spatial)
    fig_cooccurrence(args.out, pix)
    fig_component_size(args.out, cc_areas)
    fig_boundary_hist(args.out, boundary)
    fig_adjacency(args.out, agree, rand)
    fig_color_stats(args.out, groups, [w[0] for w in TRAIN_WEATHER] + [b[0] for b in TEST_BLOCKS])
    fig_metric_experiments(args.out, metric)
    fig_resolution_ceiling(args.out, metric)
    fig_mask_zoom(args.data, args.out)

    n_present = (pix > 0).sum(1)
    stats = {
        "pixel_share_pct": (pix.sum(0) / pix.sum() * 100).round(3).tolist(),
        "image_freq_pct": ((pix > 0).mean(0) * 100).round(2).tolist(),
        "classes_per_image": {"min": int(n_present.min()), "mean": float(n_present.mean()),
                              "median": float(np.median(n_present)), "max": int(n_present.max())},
        "absent_classes_per_image_mean": float(NUM_CLASSES - n_present.mean()),
        "pixel_share_by_weather_pct": {w: (pix[a:b].sum(0) / pix[a:b].sum() * 100).round(2).tolist()
                                       for w, a, b in TRAIN_WEATHER},
        "image_freq_by_weather_pct": {w: ((pix[a:b] > 0).mean(0) * 100).round(1).tolist()
                                      for w, a, b in TRAIN_WEATHER},
        "component_count_per_class": [len(a) for a in cc_areas],
        "component_area_median_px": [float(np.median(a)) if a else 0 for a in cc_areas],
        "component_frac_below_50px": [float(np.mean(np.array(a) < 50)) if a else 0 for a in cc_areas],
        "boundary_pct": {"mean": float(boundary.mean() * 100), "p80": float(np.percentile(boundary * 100, 80)),
                         "max": float(boundary.max() * 100)},
        "adjacency_agreement": {str(k): v for k, v in agree.items()},
        "random_pair_agreement": rand,
        "color_stats_median": {g: np.median(v, 0).round(3).tolist() for g, v in groups.items()},
        "metric_experiments": {k: v for k, v in metric.items() if k != "present_rate_from_train"},
        "rle_roundtrip_ok": rle_ok,
        "fragments_per_image_by_weather": fragments,
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: stats[k] for k in ["classes_per_image", "boundary_pct", "metric_experiments",
                                            "rle_roundtrip_ok"]}, indent=1))


if __name__ == "__main__":
    main()
