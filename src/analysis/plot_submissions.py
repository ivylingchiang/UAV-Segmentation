"""Plot local fold-0 score vs. Kaggle public score for every scored submission in submissions/log.csv.

Usage:
    python src/analysis/plot_submissions.py --log submissions/log.csv --out dev/figures/e02/submissions.png
"""
import argparse
import csv
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = ["S1", "S2", "S3-interim"] + [f"S{i}" for i in range(3, 50)]   # S3-interim was logged between S2 and S3


def to_float(text: str) -> float:
    m = re.search(r"\d+\.\d+", text or "")
    return float(m.group()) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="submissions/log.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.log)) if r["public_lb"]]
    names = LABELS[:len(rows)]
    local = [to_float(r["val_official"]) for r in rows]
    public = [to_float(r["public_lb"]) for r in rows]
    approx = ["approx" in r["val_official"] for r in rows]

    x = np.arange(len(rows)); w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4))
    b1 = ax.bar(x - w / 2, local, w, color="#9AA5B1", edgecolor="black", label="local, fold 0")
    b2 = ax.bar(x + w / 2, public, w, color="#4C72B0", edgecolor="black", label="Kaggle public")
    lo = min(public) - 0.05
    ax.set_ylim(lo, np.nanmax(local + public) + 0.03)
    for b, v, a in zip(b1, local, approx):
        # submissions without a leak-free local estimate (e.g. fold ensembles) are marked "n/a"
        label = "n/a" if np.isnan(v) else f"{'~' if a else ''}{v:.3f}"
        ax.text(b.get_x() + b.get_width() / 2, (lo if np.isnan(v) else v) + 0.003, label, ha="center", fontsize=8)
    for b, v in zip(b2, public):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{r['exp'].split('+')[0].split(' ')[0]}" for n, r in zip(names, rows)], fontsize=7)
    ax.set_ylabel("Official score")
    ax.set_title("Local validation (fold 0) vs. Kaggle public score per submission")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
