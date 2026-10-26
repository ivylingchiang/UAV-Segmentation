"""FDA: Fourier Domain Adaptation (Yang & Soatto, CVPR 2020, arXiv:2004.05498).

Replaces the low-frequency Fourier amplitude of a labeled training image with that of a real
degraded test image (dev/e04_implementation.md §5.3). The phase, i.e. the image structure, is
kept, so the training label stays valid. Only images are used; the mask is never read.
"""
import numpy as np

from src.data.cache import CacheReader
from src.data.dataset import read_image


def _half_size(shape, beta: float) -> int:
    return int(np.floor(min(shape[:2]) * beta / 2))


def low_freq_amplitude(img: np.ndarray, beta_max: float) -> np.ndarray:
    """Centered low-frequency amplitude block (C x (2b+1) x (2b+1)) of a float RGB image."""
    h, w = img.shape[:2]
    b = _half_size(img.shape, beta_max)
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    cy, cx = h // 2, w // 2
    return np.abs(f[cy - b: cy + b + 1, cx - b: cx + b + 1]).astype(np.float32)


def fda_transfer(src: np.ndarray, donor_amp: np.ndarray, beta: float) -> np.ndarray:
    """src: float32 RGB in [0, 1]; donor_amp: block from low_freq_amplitude (>= the block for beta).
    beta = 0 returns src unchanged."""
    h, w = src.shape[:2]
    b = _half_size(src.shape, beta)
    if b == 0:
        return src
    f = np.fft.fftshift(np.fft.fft2(src, axes=(0, 1)), axes=(0, 1))
    amp, pha = np.abs(f), np.angle(f)
    cy, cx = h // 2, w // 2
    m = donor_amp.shape[0] // 2
    amp[cy - b: cy + b + 1, cx - b: cx + b + 1] = donor_amp[m - b: m + b + 1, m - b: m + b + 1]
    out = np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * pha), axes=(0, 1)), axes=(0, 1)).real
    return np.clip(out, 0, 1).astype(np.float32)


class FDADonors:
    """Low-frequency amplitudes of the degraded test images, ordered mild -> dense."""

    def __init__(self, root: str, ids: list[int], beta_max: float = 0.05, cache_dir: str | None = None):
        cache = CacheReader(cache_dir) if cache_dir else None
        self.ids = list(ids)
        self.beta_max = beta_max
        self.amps = []
        for i in self.ids:
            img = cache.read("test_images", i) if cache else read_image(f"{root}/test/imgs/{i}.png")
            self.amps.append(low_freq_amplitude(img.astype(np.float32) / 255, beta_max))

    def __len__(self):
        return len(self.ids)
