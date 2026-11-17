"""Plot local fold-0 score vs. Kaggle public score for every scored submission in submissions/log.csv.

Usage:
    python src/analysis/plot_submissions.py --log submissions/log.csv --out dev/figures/e02/submissions.png
    python src/analysis/plot_submissions.py --report --out report/figures/fig_submissions.png

With --report, five-fold estimates (OOF of the per-fold ensembles, S18 on) are drawn in a separate color
and the bar values are rotated, as in the LaTeX report.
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
    ap.add_argument("--report", action="store_true", help="report style: separate color for five-fold estimates")
    ap.add_argument("--last", type=int, default=None, help="only the first N scored submissions (snapshot of a round)")
    args = ap.parse_args()
    if args.report:
        return plot_report(args.log, args.out)
    rows = [r for r in csv.DictReader(open(args.log)) if r["public_lb"]][:args.last]
    names = LABELS[:len(rows)]
    local = [to_float(r["val_official"]) for r in rows]
    public = [to_float(r["public_lb"]) for r in rows]
    approx = ["approx" in r["val_official"] for r in rows]

    x = np.arange(len(rows)); w = 0.36
    few = len(rows) <= 6
    fig, ax = plt.subplots(figsize=(9.5, 4))
    b1 = ax.bar(x - w / 2, local, w, color="#9AA5B1", edgecolor="black", label="local, fold 0")
    b2 = ax.bar(x + w / 2, public, w, color="#4C72B0", edgecolor="black", label="Kaggle public")
    lo = min(public) - 0.05
    ax.set_ylim(lo, np.nanmax(local + public) + (0.03 if few else 0.045))
    for b, v, a in zip(b1, local, approx):
        # submissions without a leak-free local estimate (e.g. fold ensembles) are marked "n/a"
        label = "n/a" if np.isnan(v) else f"{'~' if a else ''}{v:.3f}"
        ax.text(b.get_x() + b.get_width() / 2, (lo if np.isnan(v) else v) + 0.003, label, ha="center",
                va="bottom", fontsize=8 if few else 7, rotation=0 if few or np.isnan(v) else 90)
    for b, v in zip(b2, public):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom",
                fontsize=8 if few else 7, rotation=0 if few else 90)
    ax.set_xticks(x)
    if few:   # experiment names fit under the bars only for a handful of submissions
        ax.set_xticklabels([f"{n}\n{r['exp'].split('+')[0].split(' ')[0]}" for n, r in zip(names, rows)], fontsize=7)
    else:
        ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Official score")
    ax.set_title("Local validation (fold 0) vs. Kaggle public score per submission")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")


def five_fold(text: str) -> bool:
    return "fold OOF" in text or "cross-fitted" in text


def plot_report(log: str, out: str):
    rows = [r for r in csv.DictReader(open(log)) if r["public_lb"]]
    names = [n.replace("S3-interim", "S3*") for n in LABELS[:len(rows)]]
    local = [to_float(r["val_official"]) for r in rows]
    public = [to_float(r["public_lb"]) for r in rows]
    approx = ["approx" in r["val_official"] for r in rows]
    oof = [five_fold(r["val_official"]) for r in rows]
    first, last = names[oof.index(True)], names[len(oof) - 1 - oof[::-1].index(True)]

    x = np.arange(len(rows)); w = 0.38
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = ["#C9A227" if o else "#9AA5B1" for o in oof]
    b1 = ax.bar(x - w / 2, local, w, color=colors, edgecolor="black")
    b2 = ax.bar(x + w / 2, public, w, color="#4C72B0", edgecolor="black")
    lo = min(public) - 0.05
    ax.set_ylim(lo, np.nanmax(local + public) + 0.035)
    for b, v, a in zip(b1, local, approx):
        if np.isnan(v):
            ax.text(b.get_x() + b.get_width() / 2, lo + 0.002, "n/a", ha="center", fontsize=7)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{'~' if a else ''}{v:.3f}", ha="center",
                    va="bottom", rotation=90, fontsize=7)
    for b, v in zip(b2, public):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", rotation=90, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Official score")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#9AA5B1", edgecolor="black", label="local, fold 0"),
                       Patch(facecolor="#C9A227", edgecolor="black", label=f"local, five-fold OOF ({first}-{last})"),
                       Patch(facecolor="#4C72B0", edgecolor="black", label="Kaggle public")],
              fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
