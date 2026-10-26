"""Calibrate the Fog / Dust synthesis against the global color statistics of the test blocks
(dev/e03_implementation.md §5.1) and draw the calibration figures.

Only image-level color statistics of the test images are used (the same numbers as
dev/01_dataset.md §8); no test pixel labels exist or are used.

Usage:
    python src/analysis/weather_calib.py --data datasets/UAV_dataset \
        --out configs/weather/calib.json --fig dev/figures/e03
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.weather import DEFAULTS, KINDS, TARGETS, color_stats, load_params, synthesize

STAT_NAMES = ["Contrast (RGB std)", "Saturation", "Blue - Red"]
# Tolerance per statistic (about half the target range in dev/01_dataset.md §8).
SCALE = np.array([0.02, 0.03, 0.02])
GRID = {
    # saturation is capped at 1.6: larger gains match the statistic but turn the ground garish cyan
    "fog": {"beta": [0.5, 0.7, 0.9, 1.1], "saturation": [1.2, 1.4, 1.6],
            "gain_r": [0.7, 0.8, 0.9], "gain_b": [1.0, 1.1, 1.2]},
    # the airlight hue is fixed (dark-channel estimate): fitting it to blue-red alone makes the veil pink
    "dust": {"beta": [2.0, 2.5, 3.0, 3.5], "saturation": [1.3, 1.6, 2.0, 2.4], "near": [0.05, 0.1, 0.2]},
}
TEST_BLOCKS = {"fog": range(4800, 4900), "dust": range(4900, 5000)}


def read(root, split, i, size=None):
    img = cv2.cvtColor(cv2.imread(f"{root}/{split}/imgs/{i}.png"), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(f"{root}/{split}/masks/{i}.png", cv2.IMREAD_GRAYSCALE) if split == "train" else None
    if size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) if mask is not None else None
    return img, mask


def apply_grid_point(kind, base, point):
    p = dict(base)
    for k, v in point.items():
        if k == "gain_r":
            p["gain"] = [v, p["gain"][1], p["gain"][2]]
        elif k == "gain_b":
            p["gain"] = [p["gain"][0], p["gain"][1], v]
        else:
            p[k] = v
    return p


def median_stats(data, kind, params, severity=3, seed=0, method="physics"):
    rng = np.random.default_rng(seed)
    return np.median([color_stats(synthesize(a, kind, severity, rng, method, params)) for a, m in data], 0)


def calibrate(data, kind):
    target = np.array(list(TARGETS[kind].values()))
    keys = list(GRID[kind])
    best = None
    for values in itertools.product(*GRID[kind].values()):
        p = apply_grid_point(kind, DEFAULTS[kind], dict(zip(keys, values)))
        st = median_stats(data, kind, {kind: p})
        err = float((((st - target) / SCALE) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, p, st)
    return best


def fig_calibration(groups, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    names = list(groups)
    colors = ["#9AA5B1", "#8FB3D9", "#4C72B0", "#E3B98A", "#C4733B"]
    for k, ax in enumerate(axes):
        bp = ax.boxplot([groups[g][:, k] for g in names], showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names, rotation=20, fontsize=8)
        ax.set_title(STAT_NAMES[k])
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Synthetic weather (severity 3) vs. test Fog / Dust: global color statistics")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_samples(root, params, out, index=70, test_ids=(4850, 4950)):
    img, mask = read(root, "train", index)
    rng = np.random.default_rng(0)
    rows = []
    for kind, tid in zip(KINDS, test_ids):
        tiles = [img] + [synthesize(img, kind, s, rng, "physics", params) for s in (1, 3, 5)]
        tiles.append(read(root, "test", tid)[0])
        rows.append(tiles)
    titles = ["Original (train)", "Severity 1", "Severity 3", "Severity 5", "Real test image"]
    fig, axes = plt.subplots(2, 5, figsize=(20, 6.4))
    for r, kind in enumerate(KINDS):
        for c, tile in enumerate(rows[r]):
            ax = axes[r, c]
            ax.imshow(tile)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c])
            if c == 0:
                ax.set_ylabel(f"Synthetic {kind.capitalize()}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/UAV_dataset")
    ap.add_argument("--out", default="configs/weather/calib.json")
    ap.add_argument("--fig", default="dev/figures/e03")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    ids = np.random.default_rng(0).choice(4000, args.n, replace=False)

    # grid search at full resolution on a subset (blur and noise scales do not transfer exactly)
    small = [read(args.data, "train", i) for i in ids[:60]]
    calib, report = {}, {}
    for kind in KINDS:
        err, p, st = calibrate(small, kind)
        calib[kind] = p
        print(f"{kind}: err {err:.2f} stats {np.round(st, 3)} target {TARGETS[kind]} params {p}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(calib, f, indent=1)

    # verification at full resolution on all n images, severity 1-5
    params = load_params(args.out)
    full = [read(args.data, "train", i) for i in ids]
    groups = {"Train (original)": np.array([color_stats(a) for a, _ in full])}
    for kind in KINDS:
        rng = np.random.default_rng(1)
        report[kind] = {}
        for s in (1, 2, 3, 4, 5):
            st = np.array([color_stats(synthesize(a, kind, s, rng, "physics", params)) for a, m in full])
            report[kind][f"s{s}"] = np.round(np.median(st, 0), 4).tolist()
            if s == 3:
                groups[f"Synthetic {kind.capitalize()} s3"] = st
        test = np.array([color_stats(read(args.data, "test", i)[0]) for i in TEST_BLOCKS[kind]])
        groups[f"Test {kind.capitalize()}"] = test
        report[kind]["test"] = np.round(np.median(test, 0), 4).tolist()
        for method in ("alt", "albu"):
            report[kind][method] = np.round(median_stats(full[:50], kind, params, method=method), 4).tolist()
    report["train_original"] = np.round(np.median(groups["Train (original)"], 0), 4).tolist()
    report["columns"] = ["contrast", "saturation", "blue_red"]
    print(json.dumps(report, indent=1))

    fig_dir = Path(args.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    order = ["Train (original)", "Synthetic Fog s3", "Test Fog", "Synthetic Dust s3", "Test Dust"]
    fig_calibration({k: groups[k] for k in order}, fig_dir / "weather_calibration.png")
    fig_samples(args.data, params, fig_dir / "weather_samples.png")
    with open(fig_dir / "weather_calibration.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
