"""Run-length encoding used by the Kaggle submission (identical to assignment_requirement/submit.py)."""
import numpy as np

from src.constants import H, NUM_CLASSES, W


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask. Pixels are flattened column-major (order='F'); starts are 1-based."""
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])                  # sentinels so every run has a start and an end
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1            # 1-based positions where the value changes
    runs[1::2] -= runs[:-1:2]                                    # (start, end) pairs -> (start, length)
    return " ".join(str(x) for x in runs)


def rle_decode(rle: str, shape=(H, W)) -> np.ndarray:
    """Inverse of rle_encode. "none" (or an empty string) decodes to an all-zero mask."""
    flat = np.zeros(shape[0] * shape[1], np.uint8)
    if rle and rle != "none":
        s = np.asarray(rle.split(), dtype=np.int64)
        for start, length in zip(s[0::2] - 1, s[1::2]):
            flat[start:start + length] = 1
    return flat.reshape(shape, order="F")


def encode_label_mask(mask: np.ndarray) -> list[str]:
    """Label mask (H, W) with values 0-15 -> 16 RLE strings; absent classes become "none"."""
    out = []
    for c in range(NUM_CLASSES):
        binary = (mask == c).astype(np.uint8)
        out.append(rle_encode(binary) if binary.any() else "none")
    return out


def decode_label_mask(rles: list[str], shape=(H, W)) -> np.ndarray:
    """16 RLE strings -> label mask. Pixels claimed by no class are set to 255."""
    mask = np.full(shape, 255, np.uint8)
    for c, rle in enumerate(rles):
        mask[rle_decode(rle, shape) == 1] = c
    return mask
