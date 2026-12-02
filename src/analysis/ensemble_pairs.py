"""Why S41 (E55 x 0.6 + E56L x 0.4) beats S39 (E55 alone): pair sweeps and the gain per class and weather,
from the out-of-fold statistics written by `ensemble_tune collect` for the v12all members.

Every score uses presence thresholds fitted on all five folds for that weight vector (the `select` fit), so the
numbers are approximate and slightly optimistic; the leakage-free scores are in exact.json.

Writes a JSON read by readme_figures.py. Usage (on the RTX 5090 host, from ~/uav-seg/code):
    python src/analysis/ensemble_pairs.py ../outputs/ensemble_v12all/oof \
        --out ../outputs/ensemble_v12all/pair_analysis.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from src.constants import CLASS_NAMES, WEATHER_BLOCKS  # noqa: E402
from src.engine.ensemble_tune import stats_at  # noqa: E402
from src.postprocess.presence import approx_iou, drop_mask, fit_thresholds  # noqa: E402

BASE, PARTNER, S41_WEIGHT = "E55", "E56", 0.4      # "E56" in the members file is E56L (60 fine-tuning epochs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = {int(p.stem[4:]): dict(np.load(p)) for p in sorted(Path(args.oof_dir).glob("fold*.npz"))}
    first = next(iter(data.values()))
    grid, names = first["grid"], first["names"].tolist()
    index = np.concatenate([data[f]["index"] for f in data])

    def at(weights: dict):
        w = np.array([weights.get(n, 0.0) for n in names])
        stats = stats_at(data, int(np.abs(grid - w).sum(1).argmin()))
        return stats, approx_iou(stats, drop_mask(stats, fit_thresholds(stats)))      # N x C after the filter

    single = {}
    for n in names:
        s, f = at({n: 1.0})
        single[n] = {"raw": float(s["iou_raw"].mean()), "filtered": float(f.mean())}

    steps = sorted({round(float(x), 2) for x in grid[:, 0]})
    sweeps = {}
    for n in names:
        if n != BASE:
            sweeps[n] = [{"partner_weight": t, "filtered": float(at({BASE: 1 - t, n: t})[1].mean())} for t in steps]

    s39_stats, s39 = at({BASE: 1.0})
    _, e56l = at({PARTNER: 1.0})
    _, s41 = at({BASE: 1 - S41_WEIGHT, PARTNER: S41_WEIGHT})
    present = s39_stats["gt_present"]
    per_class = []
    for c in range(len(CLASS_NAMES)):
        d = s41[:, c] - s39[:, c]
        per_class.append({"class": c, "name": CLASS_NAMES[c],
                          "term_e55": float(s39[:, c].mean()), "term_e56l": float(e56l[:, c].mean()),
                          "term_s41": float(s41[:, c].mean()),
                          "gain_present": float(d[present[:, c]].sum() / len(d)),
                          "gain_absent": float(d[~present[:, c]].sum() / len(d))})
    weather = {}
    for name, (lo, hi) in WEATHER_BLOCKS.items():
        m = (index >= lo) & (index < hi)
        if m.any():
            weather[name] = {"e55": float(s39[m].mean()), "e56l": float(e56l[m].mean()), "s41": float(s41[m].mean())}
    p39, p56, p41 = s39.mean(1), e56l.mean(1), s41.mean(1)
    out = {"members": names, "note": "member E56 is E56L; thresholds refitted on all folds for every weight vector",
           "single": single, "sweeps": sweeps, "per_class": per_class, "weather": weather,
           "images": {"n": len(p39), "e56l_better_than_e55": float((p56 > p39).mean()),
                      "s41_better_than_e55": float((p41 > p39).mean()), "s41_worse_than_e55": float((p41 < p39).mean()),
                      "corr_e55_e56l": float(np.corrcoef(p39, p56)[0, 1])},
           "gain": {"total": float(p41.mean() - p39.mean()),
                    "present_classes": sum(r["gain_present"] for r in per_class) / len(per_class),
                    "absent_classes": sum(r["gain_absent"] for r in per_class) / len(per_class)}}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("single", "gain", "images", "weather")}, indent=1))


if __name__ == "__main__":
    main()
