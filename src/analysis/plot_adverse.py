"""Plots for Adverse-Val results written by `main.py adverse-val` (dev/e03_implementation.md §10.2).

Usage:
    python src/analysis/plot_adverse.py --runs E08a=outputs/adverse/e08a.csv [E20b=...] --fig dev/figures/e03
"""
import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.constants import CLASS_NAMES

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[r["condition"]] = {k: (float(v) if k != "condition" else v) for k, v in r.items()}
    return rows


def fig_curve(runs, out, key="official_filtered"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ("fog", "dust")):
        for (name, rows), c in zip(runs.items(), COLORS):
            sev = [s for s in range(1, 6) if f"{kind}:{s}" in rows]
            ax.plot(sev, [rows[f"{kind}:{s}"][key] for s in sev], "o-", color=c, label=name)
            if "clean" in rows:
                ax.axhline(rows["clean"][key], color=c, ls=":", lw=1)
            alt = f"alt-{kind}:3"
            if alt in rows:
                ax.plot([3], [rows[alt][key]], marker="x", ms=9, color=c, ls="none")
        ax.set_title(f"Synthetic {kind.capitalize()}")
        ax.set_xlabel("Severity")
        ax.set_xticks(range(1, 6))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Official score" + (" (presence-filtered)" if key.endswith("filtered") else ""))
    axes[0].legend(fontsize=7, title="dotted: clean val, x: Alt synthesizer", title_fontsize=7)
    fig.suptitle("Adverse-Val (fold 0): score vs. synthetic weather severity")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_per_class(name, rows, out):
    conds = [c for c in ("clean", "fog:3", "dust:3") if c in rows]
    iou = np.array([[rows[c][f"iou_{k}"] for k in range(len(CLASS_NAMES))] for c in conds])
    x = np.arange(len(CLASS_NAMES))
    w = 0.8 / len(conds)
    fig, ax = plt.subplots(figsize=(13, 4))
    for i, (c, col) in enumerate(zip(conds, ["#9AA5B1", "#4C72B0", "#C4733B"])):
        ax.bar(x + (i - (len(conds) - 1) / 2) * w, iou[i], w, color=col, edgecolor="black", lw=0.4,
               label={"clean": "Clean", "fog:3": "Fog s3", "dust:3": "Dust s3"}[c])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Dataset IoU (raw)")
    ax.set_title(f"{name}: per-class IoU on clean vs. synthetic weather (fold 0)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_summary(runs, out, key="official_filtered"):
    """Clean vs. Adverse-Val (mean of Fog s3 and Dust s3) vs. Alt per model."""
    names = list(runs)
    groups = {"Clean val": [runs[n]["clean"][key] for n in names],
              "Adverse-Val (Fog s3 + Dust s3) / 2": [(runs[n]["fog:3"][key] + runs[n]["dust:3"][key]) / 2 for n in names],
              "Alt synthesizer (mean)": [(runs[n]["alt-fog:3"][key] + runs[n]["alt-dust:3"][key]) / 2 for n in names]}
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, ((label, vals), c) in enumerate(zip(groups.items(), ["#9AA5B1", "#4C72B0", "#DD8452"])):
        bars = ax.bar(x + (i - 1) * w, vals, w, color=c, edgecolor="black", lw=0.4, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(n, 18) for n in names], fontsize=8)
    ax.set_ylim(0.54, 0.66)
    ax.set_ylabel("Official score (presence-filtered)")
    ax.set_title("Weather-augmented models on fold 0: clean vs. synthetic weather")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=path/to/adverse.csv")
    ap.add_argument("--fig", default="dev/figures/e03")
    args = ap.parse_args()
    runs = {r.split("=", 1)[0]: load(r.split("=", 1)[1]) for r in args.runs}
    fig_dir = Path(args.fig)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_curve(runs, fig_dir / "adverse_curve.png")
    if all("alt-fog:3" in r for r in runs.values()):
        fig_summary(runs, fig_dir / "v3_summary.png")
    first = next(iter(runs))
    fig_per_class(first, runs[first], fig_dir / "adverse_per_class.png")
    for name, rows in runs.items():
        print(name)
        for c, r in rows.items():
            print(f"  {c:10s} raw {r['official']:.4f} filtered {r['official_filtered']:.4f} "
                  f"fp/img {r['fp_per_img']:.2f} fn/img {r['fn_per_img']:.2f}")


if __name__ == "__main__":
    main()
