"""Report figures and numbers for the error analysis of the final model (Sec. 8), from the output of final_oof.py.

Reads only the files that final_oof.py writes (summary.json, image_scores.csv, masks/) and, for the failure
examples, the validation images and masks of the dataset. Runs on any machine with matplotlib, OpenCV and pandas.

Writes to --out:
    fig_confusion_final.png    row-normalized confusion matrix of S41 on all 4000 out-of-fold validation images
    fig_final_failures.png     image / ground truth / S41 prediction for the worst S41 image of each weather
                               (only with --root and --masks)
    fig_test_predictions_final.png  S41 test predictions on the eight test images of the baseline figure
                               (only with --test-imgs and --submission)
and prints the numbers used in the report (per-class IoU on fold 0, presence errors and filter gain per fold,
largest remaining confusions, per-weather scores, the picked failure images).

Usage (from the repository root):
    python src/analysis/final_oof_figures.py --summary outputs/gpu5090/final_oof/summary.json \
        --scores outputs/gpu5090/final_oof/image_scores.csv --out report/figures \
        [--root <dir with train/imgs and train/masks> --masks <final_oof masks dir>]
"""
import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.constants import CLASS_NAMES, NUM_CLASSES, weather_of  # noqa: E402
from src.utils.plots import colorize  # noqa: E402

WEATHERS = ("Normal", "Rain", "Snow", "Fallen")


def row_normalized(counts: np.ndarray) -> np.ndarray:
    c = counts[:, :NUM_CLASSES].astype(np.float64)
    return c / np.maximum(c.sum(1, keepdims=True), 1)


def fig_confusion(conf: np.ndarray, out: Path, title: str) -> None:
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
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def worst_per_weather(scores_csv: Path) -> list[tuple[int, str, float]]:
    rows = list(csv.DictReader(open(scores_csv)))
    picks = []
    for w in WEATHERS:
        sel = [r for r in rows if weather_of(int(r["index"])) == w]
        r = min(sel, key=lambda r: float(r["s41"]))
        picks.append((int(r["index"]), w, float(r["s41"])))
    return picks


def fig_failures(picks, root: Path, masks: Path, out: Path) -> None:
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 3.0 * len(picks)))
    for k, (i, w, s) in enumerate(picks):
        img = cv2.cvtColor(cv2.imread(str(root / "train" / "imgs" / f"{i}.png")), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(str(root / "train" / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(masks / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        for ax, im, t in zip(axes[k], (img, colorize(gt), colorize(pred)),
                             (f"image {i} ({w})", f"ground truth, {len(np.unique(gt))} classes",
                              f"final model, {len(np.unique(pred))} classes, score {s:.3f}")):
            ax.imshow(im); ax.set_title(t, fontsize=10); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


TEST_PICKS = [4050, 4300, 4500, 4700, 4810, 4850, 4910, 4960]     # same images as the baseline figure
TEST_LABELS = ["Normal", "Rain", "Snow", "Fallen", "Fog", "Fog", "Dust", "Dust"]


def fig_test_predictions(test_root: Path, submission_zip: Path, out: Path) -> None:
    """Final-model predictions, decoded from the submission CSV, on the test images of the baseline figure."""
    from src.utils.rle import decode_label_mask
    csv.field_size_limit(1 << 24)            # one RLE field can exceed the default 128 KB
    with zipfile.ZipFile(submission_zip) as zf, zf.open("submission.csv") as fh:
        wanted = {f"{i}.png" for i in TEST_PICKS}
        rows = {r[0]: r[1:] for r in csv.reader(io.TextIOWrapper(fh)) if r[0] in wanted}
    fig, axes = plt.subplots(4, 4, figsize=(16, 12.4))
    for k, (i, lab) in enumerate(zip(TEST_PICKS, TEST_LABELS)):
        img = cv2.cvtColor(cv2.imread(str(test_root / f"{i}.png")), cv2.COLOR_BGR2RGB)
        mask = decode_label_mask(rows[f"{i}.png"], img.shape[:2])
        r, c = divmod(k, 2)
        axes[r, 2 * c].imshow(img); axes[r, 2 * c + 1].imshow(colorize(mask))
        axes[r, 2 * c].set_title(f"test {i} ({lab})", fontsize=10)
        axes[r, 2 * c + 1].set_title(f"final model, {len(np.unique(mask))} classes", fontsize=10)
        axes[r, 2 * c].axis("off"); axes[r, 2 * c + 1].axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--root", default=None, help="dataset root with train/imgs and train/masks")
    ap.add_argument("--masks", default=None, help="masks/ directory written by final_oof.py")
    ap.add_argument("--test-imgs", default=None, help="directory with the test images of TEST_PICKS")
    ap.add_argument("--submission", default=None, help="submission zip of the final model (submission.csv)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path(args.summary).read_text())
    folds = sorted(d["folds"], key=int)

    print("fold scores (s41_raw s41 s39_raw s39):")
    for f in folds:
        print(f"  {f}: " + " ".join(f"{d['folds'][f][a]['official']:.4f}" for a in ("s41_raw", "s41", "s39_raw", "s39")))
    print("mean of folds:", {a: round(v, 4) for a, v in d["mean_of_folds"].items()})
    print("filter gain per fold (s41 - s41_raw):",
          [round(d["folds"][f]["s41"]["official"] - d["folds"][f]["s41_raw"]["official"], 4) for f in folds])
    print("ensemble gain per fold (s41 - s39):",
          [round(d["folds"][f]["s41"]["official"] - d["folds"][f]["s39"]["official"], 4) for f in folds])
    for a in ("s41_raw", "s41", "s39_raw", "s39"):
        fp = [d["folds"][f][a]["fp_per_img"] for f in folds]
        fn = [d["folds"][f][a]["fn_per_img"] for f in folds]
        print(f"{a}: FP/img {min(fp):.3f}-{max(fp):.3f} (all {d['all'][a]['fp_per_img']:.3f}), "
              f"FN/img {min(fn):.3f}-{max(fn):.3f} (all {d['all'][a]['fn_per_img']:.3f})")
    print("per weather, all folds:", {a: {k: round(v, 4) for k, v in d["all"][a]["weather"].items()}
                                       for a in ("s41", "s39")})

    print("per-class IoU, fold 0 (s41_raw / s39_raw) and all folds (s41):")
    pc0, pc0_39, pca = (np.array(d["folds"]["0"]["s41_raw"]["per_class"]),
                        np.array(d["folds"]["0"]["s39_raw"]["per_class"]), np.array(d["all"]["s41"]["per_class"]))
    for c, n in enumerate(CLASS_NAMES):
        print(f"  {c:2d} {n:12s} {pc0[c]:.3f} / {pc0_39[c]:.3f}   all {pca[c]:.3f}")
    print(f"  mean        {pc0.mean():.4f} / {pc0_39.mean():.4f}   all {pca.mean():.4f}")

    conf = row_normalized(np.array(d["all"]["s41"]["conf_counts"]))
    off = [(conf[r, c], r, c) for r in range(NUM_CLASSES) for c in range(NUM_CLASSES) if r != c]
    print("largest confusions (all folds, filtered):")
    for v, r, c in sorted(off, reverse=True)[:10]:
        print(f"  {CLASS_NAMES[r]:12s} -> {CLASS_NAMES[c]:12s} {v:.3f}")
    print("diagonal:", {CLASS_NAMES[c]: round(conf[c, c], 3) for c in range(NUM_CLASSES)})
    fig_confusion(conf, out / "fig_confusion_final.png",
                  "Final model, out-of-fold (4000 validation images)")

    picks = worst_per_weather(Path(args.scores))
    print("worst S41 image per weather:", picks)
    if args.root and args.masks:
        fig_failures(picks, Path(args.root), Path(args.masks), out / "fig_final_failures.png")
    if args.test_imgs and args.submission:
        fig_test_predictions(Path(args.test_imgs), Path(args.submission), out / "fig_test_predictions_final.png")


if __name__ == "__main__":
    main()
