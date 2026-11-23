"""Mask PNGs -> Kaggle CSV, strict format validation, and the E00 self-check."""
import csv
import gzip
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.constants import H, NUM_CLASSES, TEST_IDS, W
from src.utils.logger import get_logger
from src.utils.metric import official_score
from src.utils.rle import decode_label_mask, encode_label_mask

HEADER = ["img"] + [f"class_{c}" for c in range(NUM_CLASSES)]

# Fragmented masks give RLE strings longer than the csv module's default 128 KB field limit.
csv.field_size_limit(sys.maxsize)


ZIP_MEMBER = "submission.csv"


def _open_read(path):
    """Text reader for .csv, .zip (containing submission.csv) or .gz files."""
    path = str(path)
    if path.endswith(".zip"):
        zf = zipfile.ZipFile(path)
        return io.TextIOWrapper(zf.open(ZIP_MEMBER), newline="")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", newline="")
    return open(path, newline="")


def write_csv(rows: list[list[str]], out_csv: str) -> None:
    """Write a plain CSV, or a .zip containing submission.csv. Kaggle extracts uploaded
    archives and needs a .csv inside, so a bare .csv.gz is rejected; zip keeps the
    upload small because fragmented masks make the CSV hundreds of MB."""
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    if str(out_csv).endswith(".gz"):
        raise ValueError("Kaggle rejects .csv.gz uploads; use .csv or .zip")
    if str(out_csv).endswith(".zip"):
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(HEADER)
        writer.writerows(rows)
        with zipfile.ZipFile(out_csv, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(ZIP_MEMBER, buf.getvalue())
        return
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


def make_submission(mask_dir: str, out_csv: str) -> Path:
    """Encode every test mask (4000.png ... 4999.png) and validate the resulting CSV."""
    # 1. one row per test image: file name + 16 RLE strings ("none" for an absent class)
    rows = []
    for i in TEST_IDS:
        name = f"{i}.png"
        mask = cv2.imread(str(Path(mask_dir) / name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(Path(mask_dir) / name)
        rows.append([name] + encode_label_mask(mask))
    # 2. write submission.csv (or a .zip containing it) and re-read it to check the format
    write_csv(rows, out_csv)
    validate_submission(out_csv)
    get_logger().info(f"Submission written and validated: {out_csv}")
    return Path(out_csv)


def _check_rle(rle: str, n_pixels: int) -> None:
    """Assert that one RLE string is well formed (1-based, increasing starts, runs inside the image)."""
    if rle == "none":
        return
    s = np.asarray(rle.split(), dtype=np.int64)
    assert len(s) % 2 == 0 and len(s) > 0, "RLE must have (start, length) pairs"
    starts, lengths = s[0::2], s[1::2]
    assert (lengths > 0).all(), "RLE lengths must be positive"
    assert starts[0] >= 1 and (np.diff(starts) > 0).all(), "RLE starts must be 1-based and increasing"
    assert (starts + lengths - 1 <= n_pixels).all(), "RLE run exceeds the image"


def validate_submission(csv_path: str, expected_names: list[str] | None = None) -> None:
    """Raise AssertionError unless the CSV matches the Kaggle format exactly and every
    image is fully covered by exactly one class per pixel."""
    expected_names = expected_names or [f"{i}.png" for i in TEST_IDS]
    with _open_read(csv_path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    # header, image order, 17 columns, valid RLE, and every pixel covered by exactly one class
    assert header == HEADER, f"bad header: {header}"
    assert [r[0] for r in rows] == expected_names, "image names/order do not match"
    for r in rows:
        assert len(r) == len(HEADER), f"{r[0]}: expected {len(HEADER)} columns"
        for rle in r[1:]:
            _check_rle(rle, H * W)
        mask = decode_label_mask(r[1:])
        assert (mask != 255).all(), f"{r[0]}: some pixels are not covered by any class"
        coverage = sum(int(np.asarray(rle.split()[1::2], dtype=np.int64).sum()) for rle in r[1:] if rle != "none")
        assert coverage == H * W, f"{r[0]}: classes overlap or miss pixels ({coverage} != {H * W})"


def selfcheck(cfg, out_csv: str = "outputs/selfcheck/gt_val_fold0.csv") -> float:
    """E00: encode fold-0 validation GT masks, validate the CSV, decode it and score against GT.
    The score must be exactly 1.0."""
    from src.data.dataset import read_mask
    from src.data.split import get_fold

    log = get_logger()
    _, val_ids = get_fold(cfg, 0)
    root = Path(cfg.data.root) / "train" / "masks"
    gts = {f"{i}.png": read_mask(root / f"{i}.png") for i in val_ids}
    # encode -> write -> validate -> read -> decode -> score; any loss in the pipeline shows as < 1.0
    write_csv([[name] + encode_label_mask(m) for name, m in gts.items()], out_csv)
    validate_submission(out_csv, expected_names=list(gts))
    with _open_read(out_csv) as f:
        rows = list(csv.reader(f))[1:]
    scores = [official_score(decode_label_mask(r[1:]), gts[r[0]]) for r in rows]
    score = float(np.mean(scores))
    log.info(f"E00 selfcheck: {len(scores)} images, round-trip official score = {score:.6f}")
    assert score == 1.0, "round-trip score must be exactly 1.0"
    return score
