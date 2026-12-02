"""Result figures for the LaTeX report (rounds 1-9; fig_progress also the final rounds v11-v12). Reads outputs/ and
submissions/log.csv only.

Writes five figures into --out:
    fig_single_models_folds.png  single models on all five folds (best raw score per fold)
    fig_curves_fold0.png         fold-0 validation curves (ConvNeXt-T/S, DINOv3 E50-E52)
    fig_ensemble_folds.png       leakage-free ensemble estimates per fold (S18-S32)
    fig_progress.png             public score of the milestone submissions (S1-S41)
    fig_submissions.png          local vs public score of every submission

Usage (from the repository root):
    python src/analysis/report_figures.py --out report/figures --log submissions/log.csv
"""
import argparse
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]  # validated categorical order
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})

SINGLE_MODELS = [("U-Net\nEffNet-B4 40", "e08_effb4_lovasz_40ep"), ("SegFormer-B2\n40", "e10_40ep"),
                 ("U-Net\nConvNeXt-T 40", "e12a_40ep"), ("U-Net\nConvNeXt-T 60", "e12a_60ep"),
                 ("U-Net\nConvNeXt-S 40", "e12b_convnext_small"), ("U-Net\nConvNeXt-S 60", "e12b_60ep"),
                 ("DPT\nDINOv3 ViT-L 60", "e50_dpt_vitl_dinov3"), ("DPT ViT-L\nat x1.5", "e54_e50_hr15_ft10")]
FOLD0_RUNS = [("ConvNeXt-T 40", "outputs/kaggle/v7_c17/outputs/e12a_40ep/fold0/metrics.csv"),
              ("ConvNeXt-T 60", "outputs/kaggle/v7_c18/outputs/e12a_60ep/fold0/metrics.csv"),
              ("ConvNeXt-S 40", "outputs/kaggle/v7_c17/outputs/e12b_convnext_small/fold0/metrics.csv"),
              ("ConvNeXt-S 60", "outputs/kaggle/v8_c26/outputs/e12b_60ep/fold0/metrics.csv"),
              ("DINOv3 ConvNeXt-S", "outputs/lab/e52_unet_convnext_small_dinov3/fold0/metrics.csv"),
              ("DINOv3 ConvNeXt-L", "outputs/lab/e51_unet_convnext_large_dinov3/fold0/metrics.csv"),
              ("DINOv3 ViT-L + DPT", "outputs/lab/e50_dpt_vitl_dinov3/fold0/metrics.csv")]
ENSEMBLES = [("3 arch.\nequal weights", "outputs/kaggle/v6-c16/outputs/ensemble/exact.json", "baseline"),
             ("+ OOF tuning", "outputs/kaggle/v6-c16/outputs/ensemble/exact.json", "weights_and_thresholds"),
             ("fold 0 at\n40 ep", "outputs/kaggle/v7_c19/outputs/ensemble/exact.json", "weights_and_thresholds"),
             ("4 arch.", "outputs/kaggle/v7_c25/outputs/ensemble/exact.json", "weights_and_thresholds"),
             ("ConvNeXt-S\n60 ep", "outputs/kaggle/v8_c30/outputs/ensemble/exact.json", "weights_and_thresholds"),
             ("DINOv3 ViT-L\nx 5 folds", "outputs/lab/ensemble_v9e50/exact.json", "weights_and_thresholds"),
             ("DINOv3 ViT-L\n+ ConvNeXt-T/S", "outputs/lab/ensemble_v9e50add/exact.json", "weights_and_thresholds"),
             ("ViT-L at x1.5\nx 5 folds", "outputs/lab/ensemble_v9e54/exact.json", "weights_and_thresholds"),
             ("ViT-L at x1.5\n+ DINOv3 CNX-S", "outputs/lab/ensemble_v9e54add/exact.json", "weights_and_thresholds")]
MILESTONES = [("S1", "baseline"), ("S2", "presence filter"), ("S3", "EffNet-B4 + Lovász"), ("S4", "5-fold ensemble"),
              ("S11", "+10 epochs, TTA"), ("S15", "3 architectures (fold 0)"), ("S17", "fine-tuned members"),
              ("S19", "3 arch. x 5 folds, OOF tuning"), ("S20", "fold 0 at 40 epochs"), ("S22", "4 architectures"),
              ("S24", "ConvNeXt-S 60 epochs"), ("S28", "DINOv3 ViT-L x 5 folds"),
              ("S30", "+ ConvNeXt-T/S 60 epochs"), ("S31", "ViT-L at x1.5, fold 0 only"),
              ("S33", "ViT-L at x1.5 x 5 folds"), ("S32", "+ DINOv3 ConvNeXt-S"),
              ("S39", "ViT-L at x2 x 5 folds"), ("S41", "+ DINOv3 ConvNeXt-S at x1.5")]
ORGANIZER_BASELINE = 0.51583


def curve(path):
    rows = list(csv.DictReader(open(path)))
    return [int(r["epoch"]) for r in rows], [float(r["val_official"]) for r in rows]


def fold_scores(exp, root="outputs"):
    """Best raw val_official per fold, taken from metrics.csv (val_summary.json may hold TTA re-evaluations)."""
    out = {}
    for f in glob.glob(f"{root}/**/{exp}/fold*/metrics.csv", recursive=True):
        k = int(re.search(r"fold(\d)", f).group(1))
        out[k] = max(curve(f)[1])
    return [out[k] for k in range(5)]


def per_fold_plot(ax, labels, vals):
    """Five fold lines plus a labelled mean marker; vals has shape (items, folds)."""
    x = np.arange(len(labels))
    for k in range(vals.shape[1]):
        ax.plot(x, vals[:, k], color=C[k], lw=1.2, marker="o", ms=4, label=f"fold {k}", zorder=3)
    mean = vals.mean(1)
    ax.scatter(x, mean, marker="_", s=420, color=INK, lw=2, zorder=4, label="mean")
    for xi, m in zip(x, mean):
        ax.text(xi + 0.12, m, f"{m:.4f}", va="center", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.legend(ncol=6, fontsize=7, frameon=False, loc="upper left")
    return mean


def fig_single_models(out):
    scores = np.array([fold_scores(e) for _, e in SINGLE_MODELS])
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    mean = per_fold_plot(ax, [m for m, _ in SINGLE_MODELS], scores)
    ax.set_ylabel("Official score (raw)")
    ax.set_ylim(0.625, 0.805)
    fig.tight_layout()
    fig.savefig(out / "fig_single_models_folds.png", dpi=200)
    print("single-model means", dict(zip([e for _, e in SINGLE_MODELS], mean.round(4))))


def fig_curves_fold0(out):
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ends = []
    for (name, p), c in zip(FOLD0_RUNS, C):
        ep, v = curve(p)
        ax.plot(ep, v, color=c, lw=1.6)
        ends.append([ep[-1], v[-1], name, c, v[-1], max(v)])   # x, label y, name, color, true end y, best
    # direct labels at the line ends, nudged apart
    ends.sort(key=lambda e: e[1])
    gap = 0.0068
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < gap:
            ends[i][1] = ends[i - 1][1] + gap
    for e, y, name, c, y0, best in ends:
        ax.plot([e], [y0], "o", color=c, ms=4)
        ax.plot([62, 64.5], [y, y], color=c, lw=2.2, clip_on=False, solid_capstyle="round")
        ax.text(65.5, y, f"{name}  (best {best:.4f})", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, 61)
    ax.set_ylim(0.58, 0.735)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Fold-0 score (raw)")
    fig.tight_layout(rect=(0, 0, 0.68, 1))
    fig.savefig(out / "fig_curves_fold0.png", dpi=200, bbox_inches="tight")


def fig_ensemble_folds(out):
    vals = np.array([[json.load(open(p))["folds"][str(k)][key] for k in range(5)] for _, p, key in ENSEMBLES])
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    mean = per_fold_plot(ax, [n for n, _, _ in ENSEMBLES], vals)
    ax.set_ylabel("Leakage-free score")
    ax.set_ylim(0.67, 0.815)
    fig.tight_layout()
    fig.savefig(out / "fig_ensemble_folds.png", dpi=200)
    print("ensemble means", mean.round(4))


def read_log(path):
    """Submissions with a public score, named S1, S2, S3*, S3, ... in log order; a note that starts with its
    own ID ("S41: ...") overrides the generated name (the v10 augmentation ablation shifted the later IDs)."""
    rows = [r for r in csv.DictReader(open(path)) if r["public_lb"]]
    names = (["S1", "S2", "S3*"] + [f"S{i}" for i in range(3, 60)])[:len(rows)]
    names = [m.group(1) if (m := re.match(r"(S\d+\*?):", r.get("note") or "")) else n for n, r in zip(names, rows)]
    return names, rows


def fig_progress(out, names, rows):
    pub = {n: float(r["public_lb"]) for n, r in zip(names, rows)}
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    y = [pub[s] for s, _ in MILESTONES]
    x = np.arange(len(MILESTONES))
    ax.plot(x, y, color=C[0], lw=1.6, marker="o", ms=5, zorder=3)
    ax.axhline(ORGANIZER_BASELINE, color=MUTED, lw=0.9, ls="--")
    ax.text(len(MILESTONES) - 1, ORGANIZER_BASELINE + 0.004, "organizers' U-Net baseline 0.516",
            ha="right", fontsize=7, color=MUTED)
    for xi, v in zip(x, y):
        ax.text(xi, v + 0.007, f"{v:.3f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in MILESTONES], fontsize=6, rotation=35, ha="right")
    ax.set_ylabel("Kaggle public score")
    ax.set_ylim(0.50, 0.775)
    fig.tight_layout()
    fig.savefig(out / "fig_progress.png", dpi=200)


def num(t):
    m = re.search(r"\d+\.\d+", t or "")
    return float(m.group()) if m else float("nan")


def fig_submissions(out, names, rows, labels=None):
    # S26/S27/S31 rows in log.csv lack the fold field, so their local score sits in the "fold" column
    local = []
    for r in rows:
        v = num(r["val_official"])
        local.append(v if not np.isnan(v) else num(r["fold"]) if "." in r["fold"] else float("nan"))
    public = [float(r["public_lb"]) for r in rows]
    kind = []
    for n, r in zip(names, rows):
        if r["fold"].strip() == "-" and not np.isnan(num(r["val_official"])):
            kind.append("oof")
        elif n in ("S26", "S31"):
            kind.append("leak")
        else:
            kind.append("f0")
    col = {"f0": "#9AA5B1", "oof": "#eda100", "leak": "#d9d7cf"}
    x = np.arange(len(rows))
    w = 0.4
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar(x - w / 2, local, w, color=[col[k] for k in kind], edgecolor="white", lw=0.8)
    ax.bar(x + w / 2, public, w, color=C[0], edgecolor="white", lw=0.8)
    for xi, v in zip(x, local):
        if np.isnan(v):
            ax.text(xi - w / 2, 0.502, "n/a", ha="center", fontsize=5.5, color=MUTED, rotation=90)
    ax.set_xticks(x)
    if labels:   # dev/ figures show the local submission IDs
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
    else:        # report: chronological index, no local IDs
        ax.set_xticklabels([str(i + 1) for i in range(len(rows))], fontsize=6.5)
        ax.set_xlabel("Submission (chronological order)", fontsize=7)
    ax.set_ylim(0.50, 0.77)
    ax.set_ylabel("Official score")
    ax.legend(handles=[Patch(color=col["f0"], label="local, fold 0"),
                       Patch(color=col["oof"], label="local, five-fold leakage-free"),
                       Patch(color=col["leak"], label="local, fold 0 with leaking thresholds"),
                       Patch(color=C[0], label="Kaggle public")],
              fontsize=6.5, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_submissions.png", dpi=200)
    print(len(rows), "submissions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--log", default="submissions/log.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_single_models(out)
    fig_curves_fold0(out)
    fig_ensemble_folds(out)
    names, rows = read_log(a.log)
    fig_progress(out, names, rows)
    fig_submissions(out, names, rows)


if __name__ == "__main__":
    main()
