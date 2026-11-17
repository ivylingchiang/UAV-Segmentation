"""Compare finished runs on the same fold: validation curves, per-class IoU deltas and presence errors.

Every run is given as NAME=RUN_DIR, where RUN_DIR holds metrics.csv and oof_stats.npz
(for runs trained before oof_stats.npz existed, pass the npz written by `main.py oof` as
NAME=RUN_DIR:OOF_PATH). Figures use English text; numbers go to comparison.json.

Usage:
    python src/analysis/compare_runs.py --out dev/figures/e02 \
        E01=outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0:oof/e01_fold0.npz \
        E06=outputs/kaggle/v2_b1/outputs/e06_unet_r34_30ep/fold0 \
        E44=outputs/kaggle/v2_b1/outputs/e44_presence_head/fold0 \
        --pairs E06:E01 E44:E06
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.constants import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from src.postprocess.presence import approx_iou, drop_mask, load_thresholds  # noqa: E402

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3"]


def load_run(spec: str) -> tuple[str, dict]:
    name, _, rest = spec.partition("=")
    run_dir, _, oof = rest.partition(":")
    run_dir = Path(run_dir)
    z = np.load(oof or run_dir / "oof_stats.npz")
    gt, pr, iou = z["gt_present"], z["pred_area"] > 0, z["iou_raw"]
    sparse = gt.sum(1) <= 5
    stats = {k: z[k] for k in ["pred_area", "mean_prob", "presence_prob", "gt_present", "iou_raw"]}
    return name, {
        "stats": stats,
        "metrics": pd.read_csv(run_dir / "metrics.csv"),
        "official": float(iou.mean()),
        "per_class": iou.mean(0),
        "fp": float((pr & ~gt).sum(1).mean()),
        "fn": float((gt & ~pr).sum(1).mean()),
        "sparse": float(iou[sparse].mean()),
        "n_sparse": int(sparse.sum()),
    }


def fig_curves(runs: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for (name, r), col in zip(runs.items(), COLORS):
        m = r["metrics"]
        axes[0].plot(m.epoch, m.val_official, "-", color=col, label=f"{name} (best {m.val_official.max():.4f})")
        axes[1].plot(m.epoch, m.val_loss, "-", color=col, label=name)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Validation official score"); axes[0].set_ylim(0.38, None)
    axes[0].set_title("Validation score per epoch (fold 0)"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation cross-entropy")
    axes[1].set_title("Validation loss per epoch (fold 0)"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "val_curves.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_summary(runs: dict, out: Path):
    names = list(runs)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, key, title in [(axes[0], "official", "Official score (fold 0)"),
                           (axes[1], "fp", "False-positive classes per image"),
                           (axes[2], "fn", "Missed classes per image")]:
        vals = [runs[n][key] for n in names]
        bars = ax.bar([textwrap.fill(n, 16) for n in names], vals, color=COLORS[:len(names)], edgecolor="black")
        ax.tick_params(axis="x", labelsize=7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}" if key == "official" else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9)
        lo = min(vals)
        ax.set_ylim(lo * 0.97 if key == "official" else 0, max(vals) * 1.08)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_deltas(runs: dict, pairs: list[tuple[str, str]], out: Path):
    fig, axes = plt.subplots(len(pairs), 1, figsize=(13, 3.3 * len(pairs)), squeeze=False)
    for ax, (new, old) in zip(axes[:, 0], pairs):
        d = runs[new]["per_class"] - runs[old]["per_class"]
        ax.bar(range(NUM_CLASSES), d, color=["#55A868" if v >= 0 else "#C44E52" for v in d], edgecolor="black")
        for c, v in enumerate(d):
            ax.text(c, v + (0.002 if v >= 0 else -0.002), f"{v:+.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7)
        ax.axhline(0, color="black", lw=0.8)
        ax.margins(y=0.18)   # room for the value labels above and below the bars
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_xticklabels([f"{c} {n}" for c, n in enumerate(CLASS_NAMES)], rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("IoU difference")
        total = runs[new]["official"] - runs[old]["official"]
        ax.set_title(f"Per-class IoU change: {new} vs {old} (overall {total:+.4f})")
    fig.tight_layout()
    fig.savefig(out / "per_class_delta.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_filtered(runs: dict, thresholds: dict, out: Path):
    """Raw score, score after the presence filter (approximation, see src/postprocess/presence.py)
    and the oracle that removes exactly the absent classes."""
    names = list(runs)
    raw = [runs[n]["official"] for n in names]
    filt = [runs[n]["filtered"] for n in names]
    orac = [runs[n]["oracle"] for n in names]
    x = np.arange(len(names)); w = 0.27
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 3, 4.2))
    for off, vals, lab, col in [(-w, raw, "raw", "#9AA5B1"), (0, filt, "presence filter (approx.)", "#4C72B0"),
                                (w, orac, "oracle presence", "#55A868")]:
        bars = ax.bar(x + off, vals, w, label=lab, color=col, edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([textwrap.fill(n, 16) for n in names], fontsize=8)
    ax.set_ylim(min(raw) - 0.03, max(orac) + 0.03); ax.set_ylabel("Official score (fold 0)")
    ax.set_title("Raw vs. presence-filtered vs. oracle score (thresholds fitted on the baseline, folds 1-4)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "filtered_comparison.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR[:OOF_NPZ]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="NEW:OLD pairs for per-class deltas")
    ap.add_argument("--thresholds", default=None, help="presence thresholds JSON for the filtered comparison")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runs = dict(load_run(s) for s in args.runs)
    pairs = [tuple(p.split(":")) for p in args.pairs]
    if args.thresholds:
        th = load_thresholds(args.thresholds)
        for r in runs.values():
            st = r["stats"]
            r["filtered"] = float(approx_iou(st, drop_mask(st, th)).mean())
            r["oracle"] = float(np.where(~st["gt_present"] & (st["pred_area"] > 0), 1.0, st["iou_raw"]).mean())
    fig_curves(runs, out)
    fig_summary(runs, out)
    if pairs:
        fig_deltas(runs, pairs, out)
    if args.thresholds:
        fig_filtered(runs, th, out)
    summary = {n: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
                   if k not in ("metrics", "stats")} for n, r in runs.items()}
    for n, r in runs.items():
        summary[n]["best_epoch"] = int(r["metrics"].loc[r["metrics"].val_official.idxmax(), "epoch"])
        summary[n]["epochs"] = int(r["metrics"].epoch.max())
    (out / "comparison.json").write_text(json.dumps(summary, indent=1))
    for n, r in summary.items():
        print(f"{n}: official {r['official']:.4f} fp {r['fp']:.2f} fn {r['fn']:.2f} "
              f"sparse {r['sparse']:.4f} (n={r['n_sparse']}) best epoch {r['best_epoch']}/{r['epochs']}")


if __name__ == "__main__":
    main()
