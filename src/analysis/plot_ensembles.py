"""Bar chart of single models vs. ensembles on one fold, from ensemble_eval.py JSON files.

Usage:
    python src/analysis/plot_ensembles.py --json outputs/ensemble/v5_fold0_tta.json outputs/ensemble/v5_fold0_tta_sameb4.json \
        --out dev/figures/e05/fold0_ensembles.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# display names of the members (the JSON keys are experiment IDs)
LABELS = {"E08a": "EffNet-B4 30 ep", "E08-40ep": "EffNet-B4 40 ep", "E10": "SegFormer-B2", "E12a": "ConvNeXt-T"}


def label(key):
    return " + ".join(LABELS.get(k, k) for k in key.split("+"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = {}
    for path in args.json:
        rows.update(json.load(open(path))["results"])
    names = sorted(rows, key=lambda k: (k.count("+"), rows[k]["filtered"]))
    vals = [rows[n]["filtered"] for n in names]
    colors = ["#9AA5B1" if "+" not in n else ("#DD8452" if n == "E08a+E08-40ep" else "#4C72B0") for n in names]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars = ax.barh(range(len(names)), vals, color=colors, edgecolor="black", lw=0.4)
    for b, v in zip(bars, vals):
        ax.text(v + 0.0005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([label(n) for n in names], fontsize=8)
    ax.set_xlim(min(vals) - 0.01, max(vals) + 0.006)
    ax.set_xlabel("Official score, fold 0 (hflip TTA, presence-filtered)")
    ax.set_title("Single models (grey), same-architecture pair (orange), cross-architecture ensembles (blue)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
