"""Out-of-fold error analysis of the final submission (S41: E55 x 0.6 + E56L x 0.4) for the report.

For every fold k, the E55 and E56L models of fold k predict the validation images of fold k (hflip TTA). The
probabilities are mixed and filtered with the weights and presence thresholds that `ensemble_tune select` fitted
on the other four folds ("held_out" in select.json), so every score here is leakage-free and the fold scores
reproduce exact.json ("weights_and_thresholds"). E55 alone with its own held-out thresholds (S39, from the
v12e55 run) is scored on the same images for comparison.

Writes to --out:
    summary.json       per fold and overall: official score, per-class IoU, per-weather score, false-positive and
                       missed classes per image, and the confusion counts; for S41 and S39, raw and filtered
    image_scores.csv   index, fold, S41 and S39 score of every validation image
    masks/<index>.png  filtered S41 prediction of every validation image (for the failure examples)

Usage (on the RTX 5090 host, from ~/uav-seg/code):
    python src/analysis/final_oof.py --members configs/v12/ensemble_members_v12all_sel.json \
        --select ../outputs/ensemble_v12all/oof/select.json --select-e55 ../outputs/ensemble_v12e55/oof/select.json \
        --out ../outputs/final_oof --set data.root=../datasets/UAV_dataset data.cache_dir=../cache output_dir=../outputs
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.engine.common import get_device  # noqa: E402
from src.engine.ensemble_tune import fold_batches, load_members, mix  # noqa: E402
from src.postprocess.presence import apply_filter  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402
from src.utils.metric import SegMetric  # noqa: E402

ARMS = ("s41_raw", "s41", "s39_raw", "s39")


def held_out(path: str, fold: int) -> tuple[dict, dict]:
    """(weights by member name, thresholds by class) fitted without `fold`."""
    sel = json.loads(Path(path).read_text())
    h = sel["held_out"][str(fold)]
    return dict(zip(sel["names"], h["weights"])), {int(k): v for k, v in h["thresholds"].items()}


def summary(m: SegMetric) -> dict:
    fp, fn = m.presence_errors()
    return {"official": m.official(), "per_class": m.per_class_iou().tolist(), "weather": m.by_weather(),
            "fp_per_img": fp, "fn_per_img": fn, "conf_counts": m.conf.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="members JSON of the v12all run (E55 and E56 = E56L)")
    ap.add_argument("--select", required=True, help="select.json of the v12all run")
    ap.add_argument("--select-e55", required=True, help="select.json of the v12e55 run (S39 thresholds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    log, device = get_logger(), get_device()
    spec_all = json.loads(Path(args.members).read_text())
    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    total = {a: SegMetric() for a in ARMS}
    folds, rows = {}, []
    for f in args.folds:
        weights, th41 = held_out(args.select, f)
        _, th39 = held_out(args.select_e55, f)
        extra = {n: w for n, w in weights.items() if w > 0 and n not in ("E55", "E56")}
        if extra:
            raise SystemExit(f"fold {f}: unexpected members with weight > 0: {extra}")
        w41 = [weights["E55"], weights["E56"]]
        members = load_members({n: spec_all[n] for n in ("E55", "E56")}, f, device, args.set)
        fold = {a: SegMetric() for a in ARMS}
        for probs, gts, idx in fold_batches(members, f, device):
            log41 = mix(probs, w41).clamp_min(1e-8).log().cpu().numpy()
            log39 = probs[0].clamp_min(1e-8).log().cpu().numpy()
            for k, i in enumerate(idx):
                preds = {"s41_raw": log41[k].argmax(0), "s41": apply_filter(log41[k], th41),
                         "s39_raw": log39[k].argmax(0), "s39": apply_filter(log39[k], th39)}
                for arm, pred in preds.items():
                    total[arm].update(pred, gts[k], i)
                    fold[arm].update(pred, gts[k], i)
                cv2.imwrite(str(out / "masks" / f"{i}.png"), preds["s41"].astype(np.uint8))
                rows.append((i, f, float(fold["s41"].image_ious[-1].mean()), float(fold["s39"].image_ious[-1].mean())))
        folds[f] = {"weights": w41, **{a: summary(m) for a, m in fold.items()}}
        log.info(f"fold {f}: weights {w41} " + " ".join(f"{a} {m.official():.4f}" for a, m in fold.items()))
        del members
        torch.cuda.empty_cache()

    result = {"members": {"E55": spec_all["E55"], "E56L": spec_all["E56"]}, "folds": folds,
              "mean_of_folds": {a: float(np.mean([folds[f][a]["official"] for f in folds])) for a in ARMS},
              "all": {a: summary(m) for a, m in total.items()}}
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    with open(out / "image_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "fold", "s41", "s39"])
        w.writerows(rows)
    log.info("mean of folds " + " ".join(f"{a} {v:.4f}" for a, v in result["mean_of_folds"].items()))


if __name__ == "__main__":
    main()
