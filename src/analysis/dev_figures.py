"""Figures for the dev/ reports of rounds 6-9 and the results summary. Reads outputs/ and submissions/log.csv only.

Writes into --out (default dev/figures):
    e06/single_models_folds.png  e06/oof_weight_grid.png  e06/exact_gain.png
    e07/val_curves_fold0.png     e07/fold0_arms.png       e07/stage2_folds.png
    e08/kd_curves.png            e08/small60_curves.png   e08/small60_folds.png
    e09/val_curves_fold0.png     e09/single_folds.png     e09/scale_arms.png   e09/ensemble_folds.png
    summary/progress.png         summary/submissions.png  summary/single_models_folds.png
    summary/ensemble_folds.png   summary/local_vs_public.png

Usage (from the repository root):
    python src/analysis/dev_figures.py --out dev/figures --log submissions/log.csv
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import report_figures as rf  # noqa: E402  (shared style, palette and helpers)

C, INK, MUTED = rf.C, rf.INK, rf.MUTED
K = "outputs/kaggle"
LAB = "outputs/lab"
ENS = {"v6": f"{K}/v6-c16/outputs/ensemble", "v7": f"{K}/v7_c19/outputs/ensemble", "v7s2": f"{K}/v7_c25/outputs/ensemble",
       "swap": f"{K}/v8_c30/outputs/ensemble", "add": f"{K}/v8_c31/outputs/ensemble",
       "e50": f"{LAB}/ensemble_v9e50", "e50add": f"{LAB}/ensemble_v9e50add",
       "e54": f"{LAB}/ensemble_v9e54", "e54add": f"{LAB}/ensemble_v9e54add"}


def rows_of(path):
    return list(csv.DictReader(open(path)))


def exact(name, key="weights_and_thresholds"):
    d = json.load(open(f"{ENS[name]}/exact.json"))["folds"]
    return [d[str(k)][key] for k in range(5)]


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def fold_panel(ax, items, ylabel, pad=0.012):
    """items: [(label, five fold values)]. One line per fold; the mean is a black bar with its value on top."""
    vals = np.array([v for _, v in items])
    x = np.arange(len(items))
    for k in range(5):
        ax.plot(x, vals[:, k], color=C[k], lw=1.2, marker="o", ms=4, zorder=3)
    mean = vals.mean(1)
    ax.scatter(x, mean, marker="_", s=420, color=INK, lw=2, zorder=4)
    for xi, m in zip(x, mean):
        ax.text(xi, vals.max() + 1.1 * pad, f"mean {m:.4f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in items], fontsize=6.8)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.45, len(items) - 0.55)
    ax.set_ylim(vals.min() - pad, vals.max() + 2.2 * pad)


def fold_legend(fig, y=1.0):
    h = [Line2D([], [], color=C[k], lw=1.2, marker="o", ms=4, label=f"fold {k}") for k in range(5)]
    h.append(Line2D([], [], color=INK, lw=2, label="mean of the five folds"))
    fig.legend(handles=h, ncol=6, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, y))


def curve_panel(ax, runs, xlim, ylim, gap, ylabel="Fold-0 score (raw)", key="val_official"):
    """runs: [(label, metrics.csv)]. Lines labelled at their right end with the best value."""
    ends = []
    for (name, p), c in zip(runs, C):
        r = rows_of(p)
        ep, v = [int(x["epoch"]) for x in r], [float(x[key]) for x in r]
        ax.plot(ep, v, color=c, lw=1.6)
        ax.plot([ep[-1]], [v[-1]], "o", color=c, ms=4)
        ends.append([v[-1], name, c, max(v)])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < gap:
            ends[i][0] = ends[i - 1][0] + gap
    span = xlim[1] - xlim[0]
    for y, name, c, best in ends:
        ax.plot([xlim[1] + 0.03 * span, xlim[1] + 0.07 * span], [y, y], color=c, lw=2.2, clip_on=False,
                solid_capstyle="round")
        ax.text(xlim[1] + 0.09 * span, y, f"{name}  (best {best:.4f})", va="center", fontsize=7, color=INK)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)


def dot_panel(ax, items, series, xlabel, ref=None, loc="lower left"):
    """Dot plot. items: [(label, {series: value})], series: [(key, legend, color)]."""
    y = np.arange(len(items))[::-1]
    for key, leg, c in series:
        xs = [d.get(key, np.nan) for _, d in items]
        ax.scatter(xs, y, s=34, color=c, zorder=3, label=leg)
    for yi, (_, d) in zip(y, items):
        xs = [d[k] for k, _, _ in series if k in d]
        ax.plot([min(xs), max(xs)], [yi, yi], color=MUTED, lw=0.8, zorder=2)
        ax.text(max(xs), yi + 0.28, f"{d[series[-1][0]] if series[-1][0] in d else max(xs):.4f}", fontsize=6.5,
                color=INK, ha="center")
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=0.9, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in items], fontsize=7)
    ax.set_ylim(-0.6, len(items) - 0.2)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6.5, frameon=False, loc=loc)


# ---------------------------------------------------------------- round 6
def e06(out):
    f0 = [("U-Net EffNet-B4\n30 + 10 (F0, round 4)", rf.fold_scores("v4_f0_finetune"))]
    b4 = rf.fold_scores("e08_effb4_lovasz_40ep")
    seg = [max(float(r["val_official"]) for r in rows_of(f"{K}/v5_c9/outputs/e10_ft10/fold0/metrics.csv"))]
    cnx = [max(float(r["val_official"]) for r in rows_of(f"{K}/v5_c9/outputs/e12a_ft10/fold0/metrics.csv"))]
    for k in range(1, 5):
        c = "v6_c12" if k < 3 else "v6_c13"
        seg.append(max(float(r["val_official"]) for r in rows_of(f"{K}/{c}/outputs/e10_40ep/fold{k}/metrics.csv")))
        c = "v6_c10" if k < 3 else "v6_c11"
        cnx.append(max(float(r["val_official"]) for r in rows_of(f"{K}/{c}/outputs/e12a_40ep/fold{k}/metrics.csv")))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    fold_panel(ax, f0 + [("U-Net EffNet-B4\n40", b4), ("SegFormer-B2\n40 (fold 0: 30 + 10)", seg),
                         ("U-Net ConvNeXt-T\n40 (fold 0: 30 + 10)", cnx)], "Official score (raw)")
    fold_legend(fig, 0.9)
    save(fig, out, "single_models_folds.png")

    grid = json.load(open(f"{ENS['v6']}/oof/select.json"))["grid"]
    w = np.array([g["weights"] for g in grid])
    s = np.array([g["baseline"] for g in grid])
    x, y = w[:, 1] + 0.5 * w[:, 2], w[:, 2] * np.sqrt(3) / 2
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    sc = ax.scatter(x, y, c=s, s=150, cmap="Blues", vmin=0.690, vmax=s.max(), edgecolor=MUTED, lw=0.4, zorder=3)
    i = int(s.argmax())
    ax.scatter([x[i]], [y[i]], s=330, facecolor="none", edgecolor=C[1], lw=1.8, zorder=4)
    ax.annotate(f"best {s[i]:.4f}\nB4 {w[i, 0]:.1f} / SegFormer {w[i, 1]:.1f}\n/ ConvNeXt {w[i, 2]:.1f}",
                (x[i], y[i]), (0.98, 0.42), fontsize=7, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=C[1], lw=0.9))
    single = {tuple(g["weights"]): g["baseline"] for g in grid}
    ax.text(0, -0.065, f"EffNet-B4 only\n{single[(1.0, 0.0, 0.0)]:.4f}", ha="center", va="top", fontsize=7)
    ax.text(1, -0.065, f"SegFormer-B2 only\n{single[(0.0, 1.0, 0.0)]:.4f}", ha="center", va="top", fontsize=7)
    ax.text(0.5, np.sqrt(3) / 2 + 0.06, f"ConvNeXt-T only  {single[(0.0, 0.0, 1.0)]:.4f}", ha="center", fontsize=7)
    ax.set_xlim(-0.2, 1.95)
    ax.set_ylim(-0.2, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02, extend="min")
    cb.set_label("Five-fold OOF score\n(old thresholds, approximate)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, out, "oof_weight_grid.png")

    base = np.array(exact("v6", "baseline"))
    th = np.array(exact("v6", "thresholds_only")) - base
    wt = np.array(exact("v6")) - base
    th, wt = np.append(th, th.mean()), np.append(wt, wt.mean())
    xs = np.arange(6)
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    ax.bar(xs - 0.2, th, 0.38, color=C[0], label="re-fitted thresholds only")
    ax.bar(xs + 0.2, wt, 0.38, color=C[1], label="re-fitted weights and thresholds")
    for xi, a, b in zip(xs, th, wt):
        ax.text(xi - 0.2, a + 0.00005, f"{a:.4f}", ha="center", fontsize=5.8)
        ax.text(xi + 0.2, b + 0.00005, f"{b:.4f}", ha="center", fontsize=5.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"fold {k}" for k in range(5)] + ["mean"], fontsize=7)
    ax.set_ylabel("Gain over equal weights\n+ old thresholds")
    ax.set_ylim(0, 0.0029)
    ax.legend(fontsize=6.8, frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, out, "exact_gain.png")


# ---------------------------------------------------------------- round 7
def e07(out):
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    curve_panel(ax, [("ConvNeXt-T 40 epochs", f"{K}/v7_c17/outputs/e12a_40ep/fold0/metrics.csv"),
                     ("ConvNeXt-T 60 epochs", f"{K}/v7_c18/outputs/e12a_60ep/fold0/metrics.csv"),
                     ("ConvNeXt-S 40 epochs", f"{K}/v7_c17/outputs/e12b_convnext_small/fold0/metrics.csv"),
                     ("SegFormer-B2 40 epochs", f"{K}/v7_c18/outputs/e10_40ep/fold0/metrics.csv")],
                (10, 61), (0.585, 0.69), 0.006)
    fig.subplots_adjust(left=0.09, right=0.6, bottom=0.16, top=0.97)
    save(fig, out, "val_curves_fold0.png")

    m = json.load(open(f"{K}/v7_c20/outputs/arms/members.json"))
    t = json.load(open(f"{K}/v7_c20/outputs/arms/tta.json"))
    ser = [("raw", "raw", "#9AA5B1"), ("filtered", "after presence filter", C[0])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    dot_panel(a, [("S20: B4 / SegFormer / Tiny 40", m["s20"]), ("Tiny 40 -> Tiny 60", m["t60"]),
                  ("Tiny 40 -> Small 40", m["small"]), ("+ Small 40 (equal weights)", m["t40_small_eq"]),
                  ("+ Small 40 (0.2/0.2/0.3/0.3)", m["t40_small"]), ("Tiny 60 + Small 40", m["t60_small"])],
              ser, "Fold-0 ensemble score", ref=m["s20"]["filtered"])
    a.set_title("Members", fontsize=8, loc="left")
    dot_panel(b, [("hflip only", t["s20"]), ("hflip + x1.25", t["x1.25"]), ("hflip + x1.5", t["x1.5"]),
                  ("hflip + x1.25 + x1.5", t["x1.25_x1.5"])], ser, "Fold-0 ensemble score", ref=t["s20"]["filtered"], loc="upper left")
    b.set_title("Upscaled test-time augmentation (S20 members)", fontsize=8, loc="left")
    fig.tight_layout()
    save(fig, out, "fold0_arms.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.1), gridspec_kw={"width_ratios": [1, 1.35]})
    fold_panel(a, [("ConvNeXt-T\n40", rf.fold_scores("e12a_40ep")), ("ConvNeXt-S\n40", rf.fold_scores("e12b_convnext_small")),
                   ("ConvNeXt-T\n60", rf.fold_scores("e12a_60ep"))], "Official score (raw)")
    a.set_title("Single models", fontsize=8, loc="left")
    fold_panel(b, [("S20\n3 arch., tuned", exact("v7")), ("4 arch., equal\nweights, old thr.", exact("v7s2", "baseline")),
                   ("4 arch., OOF\nthresholds", exact("v7s2", "thresholds_only")), ("S22: 4 arch., OOF\nweights + thr.", exact("v7s2"))],
               "Leakage-free score")
    b.set_title("Ensembles (leave-one-fold-out)", fontsize=8, loc="left")
    fig.tight_layout()
    fold_legend(fig)
    save(fig, out, "stage2_folds.png")


# ---------------------------------------------------------------- round 8
def e08(out):
    ctrl = rows_of(f"{K}/v7_c17/outputs/e12a_40ep/fold0/metrics.csv")
    kd = [("E31  (alpha 1, T 2)", f"{K}/v8_c26/outputs/e31_kd_convnext_tiny/fold0/metrics.csv"),
          ("E31b (alpha 0.5, T 1, warm-up)", f"{K}/v8_c27/outputs/e31b_kd_a05_t1/fold0/metrics.csv"),
          ("E31c (alpha 0.25, T 2, warm-up)", f"{K}/v8_c27/outputs/e31c_kd_a025_t2/fold0/metrics.csv")]
    ep = np.arange(1, 41)
    c0 = np.array([float(r["val_official"]) for r in ctrl])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 2.9))
    for (name, p), c in zip(kd, [C[1], C[0], C[2]]):
        v = np.array([float(r["val_official"]) for r in rows_of(p)])
        a.plot(ep, v - c0, color=c, lw=1.6, label=f"{name}: {v.max() - c0.max():+.4f} at the end")
    a.axhline(0, color=INK, lw=0.9)
    a.axhspan(-0.005, 0.005, color=MUTED, alpha=0.12, lw=0)
    a.text(39.5, 0.0058, "seed noise (about 0.005)", fontsize=6.5, color=MUTED, ha="right")
    a.set_xlabel("Epoch")
    a.set_ylabel("Fold-0 score minus control (no KD)")
    a.set_ylim(-0.052, 0.012)
    a.legend(fontsize=6.5, frameon=False, loc="lower right")
    r = rows_of(kd[0][1])
    tot, k = np.array([float(x["train_loss"]) for x in r]), np.array([float(x["train_kd"]) for x in r])
    b.plot(ep, tot, color=INK, lw=1.6, label="E31 total loss")
    b.plot(ep, k, color=C[1], lw=1.6, label="E31 KD term")
    b.plot(ep, tot - k, color=C[0], lw=1.6, label="E31 ground-truth terms")
    b.plot(ep, [float(x["train_loss"]) for x in ctrl], color=C[0], lw=1.3, ls="--", label="control loss")
    b.set_yscale("log")
    b.set_xlabel("Epoch")
    b.set_ylabel("Training loss (log scale)")
    b.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    save(fig, out, "kd_curves.png")

    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    curve_panel(ax, [("ConvNeXt-T 40 epochs", f"{K}/v7_c17/outputs/e12a_40ep/fold0/metrics.csv"),
                     ("ConvNeXt-T 60 epochs", f"{K}/v7_c18/outputs/e12a_60ep/fold0/metrics.csv"),
                     ("ConvNeXt-S 40 epochs", f"{K}/v7_c17/outputs/e12b_convnext_small/fold0/metrics.csv"),
                     ("ConvNeXt-S 60 epochs", f"{K}/v8_c26/outputs/e12b_60ep/fold0/metrics.csv")],
                (20, 61), (0.635, 0.695), 0.0042)
    fig.subplots_adjust(left=0.09, right=0.6, bottom=0.16, top=0.97)
    save(fig, out, "small60_curves.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 3.1), gridspec_kw={"width_ratios": [1, 1.6]})
    fold_panel(a, [("ConvNeXt-S\n40", rf.fold_scores("e12b_convnext_small")), ("ConvNeXt-T\n60", rf.fold_scores("e12a_60ep")),
                   ("ConvNeXt-S\n60", rf.fold_scores("e12b_60ep"))], "Official score (raw)")
    a.set_title("Single models", fontsize=8, loc="left")
    fold_panel(b, [("S22\n(Small 40)", exact("v7s2")), ("swap\nequal, old thr.", exact("swap", "baseline")),
                   ("S24: swap\nweights + thr.", exact("swap")), ("add\nequal, old thr.", exact("add", "baseline")),
                   ("S25: add\nweights + thr.", exact("add"))], "Leakage-free score")
    b.set_title("Ensembles (leave-one-fold-out)", fontsize=8, loc="left")
    fig.tight_layout()
    fold_legend(fig)
    save(fig, out, "small60_folds.png")


# ---------------------------------------------------------------- round 9
def e09(out):
    fig, ax = plt.subplots(figsize=(9.6, 3.3))
    curve_panel(ax, [("ConvNeXt-S, supervised, enc. lr x1", f"{K}/v8_c26/outputs/e12b_60ep/fold0/metrics.csv"),
                     ("ConvNeXt-S, supervised, enc. lr x0.1", f"{K}/v9_c32/outputs/e12b_60ep_enclr01/fold0/metrics.csv"),
                     ("E52: ConvNeXt-S, DINOv3, enc. lr x1", f"{LAB}/e52_unet_convnext_small_dinov3/fold0/metrics.csv"),
                     ("E52b: ConvNeXt-S, DINOv3, enc. lr x0.1", f"{K}/v9_c32/outputs/e52b_dinov3_small_enclr01/fold0/metrics.csv"),
                     ("E51: ConvNeXt-L, DINOv3, enc. lr x1", f"{LAB}/e51_unet_convnext_large_dinov3/fold0/metrics.csv"),
                     ("E50: DPT + ViT-L/16, DINOv3", f"{LAB}/e50_dpt_vitl_dinov3/fold0/metrics.csv")],
                (5, 61), (0.58, 0.73), 0.0075)
    fig.subplots_adjust(left=0.08, right=0.53, bottom=0.15, top=0.97)
    save(fig, out, "val_curves_fold0.png")

    e50 = rf.fold_scores("e50_dpt_vitl_dinov3")
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    fold_panel(ax, [("ConvNeXt-S 60\nsupervised", rf.fold_scores("e12b_60ep")),
                    ("E52b: ConvNeXt-S\nDINOv3, enc. lr x0.1", rf.fold_scores("e52b_dinov3_small_enclr01")),
                    ("E50: DPT + ViT-L/16\nDINOv3", e50),
                    ("E54: E50 fine-tuned\nat x1.5", rf.fold_scores("e54_e50_hr15_ft10"))], "Official score (raw)", pad=0.014)
    e54 = max(float(r["val_official"]) for r in rows_of(f"{LAB}/e54_e50_hr15_ft10/fold0/metrics.csv"))
    fold_legend(fig, 0.9)
    save(fig, out, "single_folds.png")

    s = json.load(open(f"{LAB}/e50_scale_arms/fold0.json"))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    dot_panel(ax, [("x1 (native size)", s["s1"]), ("x1.25 only", s["only_x1.25"]), ("x1.5 only", s["only_x1.5"]),
                   ("x1 + x1.25", s["s1_x1.25"]), ("x1 + x1.5", s["s1_x1.5"]), ("x1 + x1.25 + x1.5", s["s1_x1.25_x1.5"]),
                   ("E54: fine-tuned at x1.5 (no hflip)", {"raw": e54})],
              [("filtered", "after presence filter (v4_f0_tta)", "#9AA5B1"), ("raw", "raw", C[0])],
              "E50 fold-0 score (all inference-scale rows with hflip)", ref=s["s1"]["raw"], loc="upper right")
    save(fig, out, "scale_arms.png")

    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    fold_panel(ax, [("S24: 4 CNN /\nSegFormer arch.", exact("swap")), ("S29: E50\nold thresholds", exact("e50", "baseline")),
                    ("S28: E50\nOOF thresholds", exact("e50")), ("E50 + 4 arch.\nequal weights", exact("e50add", "baseline")),
                    ("S30: E50 + Tiny 60\n+ Small 60, tuned", exact("e50add")), ("S33: E54\nOOF thresholds", exact("e54")),
                    ("S32: E54 + E52b\ntuned", exact("e54add"))], "Leakage-free score", pad=0.013)
    fold_legend(fig, 0.9)
    save(fig, out, "ensemble_folds.png")


# ---------------------------------------------------------------- summary
def summary(out, log):
    tmp = out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    names, rows = rf.read_log(log)
    rf.fig_single_models(tmp)
    rf.fig_ensemble_folds(tmp)
    rf.fig_progress(tmp, names, rows)
    rf.fig_submissions(tmp, names, rows, labels=names)
    for f in ("single_models_folds", "ensemble_folds", "progress", "submissions"):
        shutil.move(str(tmp / f"fig_{f}.png"), str(out / f"{f}.png"))
        print("wrote", out / f"{f}.png")
    tmp.rmdir()

    pts = [(n, rf.num(r["val_official"]), float(r["public_lb"])) for n, r in zip(names, rows)
           if r["fold"].strip() == "-" and not np.isnan(rf.num(r["val_official"]))]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    lx, ly = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
    a, b = np.polyfit(lx, ly, 1)
    xs = np.array([lx.min() - 0.003, lx.max() + 0.003])
    ax.plot(xs, a * xs + b, color=MUTED, lw=0.9, ls="--")
    ax.scatter(lx, ly, s=28, color=C[0], zorder=3)
    left = {"S19", "S21", "S23", "S25", "S29", "S33"}
    for n, x, y in pts:
        ax.text(x - 0.0012 if n in left else x + 0.0012, y, n, fontsize=6.8, va="center",
                ha="right" if n in left else "left", color=INK)
    ax.text(0.03, 0.95, f"least-squares fit: public = {a:.2f} x local {b:+.3f}\n"
                        f"mean local - public gap {np.mean(lx - ly):.3f}", transform=ax.transAxes, fontsize=6.8,
            va="top", color=MUTED)
    ax.set_xlabel("Local five-fold leakage-free estimate")
    ax.set_ylabel("Kaggle public score")
    save(fig, out, "local_vs_public.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dev/figures")
    ap.add_argument("--log", default="submissions/log.csv")
    a = ap.parse_args()
    out = Path(a.out)
    e06(out / "e06")
    e07(out / "e07")
    e08(out / "e08")
    e09(out / "e09")
    summary(out / "summary", a.log)


if __name__ == "__main__":
    main()
