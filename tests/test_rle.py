import importlib.util
from pathlib import Path

import numpy as np

from src.utils.rle import decode_label_mask, encode_label_mask, rle_decode, rle_encode

ROOT = Path(__file__).resolve().parents[1]


def _official_rle_encode():
    """Load rle_encode from the untouched assignment_requirement/submit.py without running its script body."""
    src = (ROOT / "assignment_requirement" / "submit.py").read_text()
    func_src = src[src.index("def rle_encode"):src.index("# 資料夾")]
    ns = {"np": np}
    exec(func_src, ns)
    return ns["rle_encode"]


def test_roundtrip_random_masks():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = (rng.random((600, 800)) < rng.random()).astype(np.uint8)
        assert np.array_equal(rle_decode(rle_encode(m)), m)


def test_matches_official_encoder():
    official = _official_rle_encode()
    rng = np.random.default_rng(1)
    for _ in range(10):
        m = (rng.random((600, 800)) < 0.3).astype(np.uint8)
        assert rle_encode(m) == official(m)


def test_column_major_order():
    m = np.zeros((600, 800), np.uint8)
    m[:, 0] = 1                      # whole first column -> one run starting at pixel 1
    assert rle_encode(m) == "1 600"
    m = np.zeros((600, 800), np.uint8)
    m[0, 1] = 1                      # first pixel of the second column
    assert rle_encode(m) == "601 1"


def test_none_and_label_roundtrip():
    assert not rle_decode("none").any()
    rng = np.random.default_rng(2)
    label = rng.integers(0, 12, (600, 800)).astype(np.uint8)   # classes 12-15 absent
    rles = encode_label_mask(label)
    assert rles[12:] == ["none"] * 4
    assert np.array_equal(decode_label_mask(rles), label)
