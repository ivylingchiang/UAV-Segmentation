"""Synthetic Fog / Dust for the unseen test weathers (dev/e03_implementation.md §5).

Both effects follow the atmospheric scattering model I = J t + A (1 - t), t = exp(-beta d),
with a pseudo-depth map d estimated from the image only (bright, flat regions near the top are
far; other pixels get farther toward the top of the frame). Fog additionally changes the scene's
color grading (orange sky, blue-green ground) and may add light shafts; Dust adds non-uniform
density and a slight blur.

The label mask is deliberately never used: a first version took the depth and the sky region
from the mask, so the synthetic haze traced the sky/bg boundary exactly and the model could read
the labels off the haze (dev/e03_implementation.md §16.6).

Parameters are calibrated so that severity 3 matches the global color statistics of the test
Fog / Dust blocks (dev/01_dataset.md §8; src/analysis/weather_calib.py). Severity is
continuous in [1, 5]. All core functions take float32 RGB in [0, 1]; the mask is never changed.
"""
import json
import zlib

import cv2
import numpy as np

KINDS = ("fog", "dust")

# Severity 3 parameters; overwritten by configs/weather/calib.json when given.
DEFAULTS = {
    "fog": {
        "beta": 0.8,                          # haze density at severity 3
        "airlight": [0.62, 0.66, 0.72],       # blue-grey
        "gain": [0.80, 1.00, 1.10],           # RGB gain on non-sky pixels (blue-green grade)
        "sky_top": [0.30, 0.27, 0.36],        # vertical gradient that replaces the sky color
        "sky_horizon": [0.82, 0.62, 0.55],
        "sky_alpha": 0.8,
        "saturation": 1.0,                    # chroma gain after the haze (test Fog keeps its colors)
        "rays_p": 0.5,
        "rays_strength": 0.10,
    },
    "dust": {
        "beta": 2.0,
        "airlight": [0.80, 0.73, 0.68],       # dark-channel estimate on test Dust (e03 §2.3)
        "near": 0.1,
        "blur": 0.6,
        "saturation": 1.0,
    },
}

# Color statistics of the test blocks (medians, dev/01_dataset.md §8) used as calibration targets.
TARGETS = {
    "fog": {"contrast": 0.186, "saturation": 0.266, "blue_red": 0.061},
    "dust": {"contrast": 0.141, "saturation": 0.232, "blue_red": -0.099},
}


def load_params(path: str | None) -> dict:
    params = {k: dict(v) for k, v in DEFAULTS.items()}
    if path:
        with open(path) as f:
            for kind, p in json.load(f).items():
                params[kind].update(p)
    return params


def _scale(severity: float) -> float:
    """Density multiplier: 0.5 at severity 1, 1.0 at 3, 1.5 at 5."""
    return 0.5 + 0.25 * (severity - 1)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sky_estimate(img: np.ndarray) -> np.ndarray:
    """Soft sky map in [0, 1] from the image alone: bright, low-texture pixels in the upper part
    of the frame. Computed at 1/4 resolution and smoothed, so it has no sharp edges."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    lum = small.mean(2)
    texture = cv2.GaussianBlur(np.abs(cv2.Laplacian(lum, cv2.CV_32F)), (0, 0), 2)
    y = np.linspace(0, 1, small.shape[0], dtype=np.float32)[:, None]
    prior = np.clip((0.75 - y) / 0.35, 0, 1)
    p = _sigmoid((lum - 0.45) / 0.06) * _sigmoid((0.03 - texture) / 0.01) * prior
    p = cv2.GaussianBlur(p.astype(np.float32), (0, 0), 2)
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)


def pseudo_depth(img: np.ndarray, gamma: float = 1.5, near: float = 0.2, sky=None) -> np.ndarray:
    """Normalized depth in [0, 1] (1 = far) from the image only: a row prior (farther toward the
    top) raised to 1 where the soft sky estimate is high."""
    h, w = img.shape[:2]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    d = near + (1 - near) * (1 - y) ** gamma
    sky = sky_estimate(img) if sky is None else sky
    return np.clip(np.maximum(d, sky), 0, 1).astype(np.float32)


def lowfreq_noise(shape: tuple[int, int], rng: np.random.Generator, factor: int = 8) -> np.ndarray:
    """Zero-mean, unit-std smooth noise; generated at 1/factor resolution for speed."""
    h, w = shape
    small = rng.standard_normal((max(h // factor, 2), max(w // factor, 2))).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return (big - big.mean()) / (big.std() + 1e-6)


def haze(img, depth, beta, airlight, noise=None, amount=0.15):
    t = beta * depth
    if noise is not None:
        t = t * (1 + amount * noise)
    t = np.exp(-np.clip(t, 0, None))[..., None]
    return img * t + np.asarray(airlight, np.float32) * (1 - t)


def saturate(img, gain):
    """Scale chroma around the per-pixel luma; gain 1 leaves the image unchanged."""
    if gain == 1:
        return img
    luma = img @ np.array([0.299, 0.587, 0.114], np.float32)
    return luma[..., None] + gain * (img - luma[..., None])


def light_rays(shape, rng: np.random.Generator) -> np.ndarray:
    """Radial light shafts from a random source in the upper part of the frame, in [0, 1]."""
    h, w = shape
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(-0.1, 0.3) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = np.arctan2(yy - cy, xx - cx)
    # smooth random profile over the angle -> streaks
    bins = 180
    profile = cv2.GaussianBlur(rng.random((1, bins)).astype(np.float32), (0, 0), 3).ravel()
    profile = np.clip((profile - profile.mean()) / (profile.std() + 1e-6), 0, None)
    a = (angle + np.pi) / (2 * np.pi) * (bins - 1)
    streak = np.interp(a.ravel(), np.arange(bins), profile).reshape(h, w)
    dist = np.hypot(yy - cy, xx - cx) / np.hypot(h, w)
    return (streak * np.exp(-2.5 * dist)).astype(np.float32)


def synth_fog(img: np.ndarray, severity: float, rng: np.random.Generator, p: dict | None = None) -> np.ndarray:
    p = p or DEFAULTS["fog"]
    h, w = img.shape[:2]
    k = min(1.0, severity / 3)                       # color-grade strength saturates at severity 3
    sky = sky_estimate(img)
    s3 = sky[..., None]
    gain = 1 + k * (np.asarray(p["gain"], np.float32) - 1)
    out = s3 * img + (1 - s3) * img * gain
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    grad = (1 - y) * np.asarray(p["sky_top"], np.float32) + y * np.asarray(p["sky_horizon"], np.float32)
    a = k * p["sky_alpha"] * s3
    out = (1 - a) * out + a * grad
    # chroma gain on the scene (not on the veil), so near objects keep their colors
    out = np.clip(saturate(out, 1 + k * (p["saturation"] - 1)), 0, 1)
    depth = pseudo_depth(img, sky=sky)
    out = haze(out, depth, p["beta"] * _scale(severity), p["airlight"], lowfreq_noise((h, w), rng))
    if rng.random() < p["rays_p"]:
        warm = np.array([1.0, 0.85, 0.7], np.float32)
        out = out + p["rays_strength"] * k * light_rays((h, w), rng)[..., None] * warm
    return np.clip(out, 0, 1).astype(np.float32)


def synth_dust(img: np.ndarray, severity: float, rng: np.random.Generator, p: dict | None = None) -> np.ndarray:
    p = p or DEFAULTS["dust"]
    h, w = img.shape[:2]
    # jitter mostly the brightness of the veil; a per-channel jitter quickly turns it pink
    jitter = rng.uniform(-0.05, 0.05) + rng.uniform(-0.015, 0.015, 3)
    airlight = np.asarray(p["airlight"], np.float32) + jitter.astype(np.float32)
    depth = pseudo_depth(img, near=p["near"])
    out = np.clip(saturate(img, p["saturation"]), 0, 1)
    out = haze(out, depth, p["beta"] * _scale(severity), airlight, lowfreq_noise((h, w), rng), 0.1)
    sigma = p["blur"] * _scale(severity) * w / 800
    if sigma > 0.1:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    return np.clip(out, 0, 1).astype(np.float32)


# Held-out synthesizer for Adverse-Val-Alt (never used in training): depth-independent
# contrast reduction toward a tinted veil.
ALT = {"fog": ([0.55, 0.60, 0.70], 0.59), "dust": ([0.75, 0.65, 0.55], 0.45)}


def synth_alt(img: np.ndarray, kind: str, severity: float = 3) -> np.ndarray:
    tint, c3 = ALT[kind]
    c = float(np.clip(1 - (1 - c3) * _scale(severity), 0.05, 1))
    return np.clip(img * c + np.asarray(tint, np.float32) * (1 - c), 0, 1).astype(np.float32)


def synth_albu(img: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """E20a: Albumentations RandomFog (not calibrated) followed by a random color cast."""
    import albumentations as A
    coef = float(np.clip(0.15 * severity, 0.1, 0.9))
    fog = A.RandomFog(fog_coef_range=(coef, coef), alpha_coef=0.1, p=1.0)
    fog.set_random_seed(int(rng.integers(2 ** 31)))
    out = fog(image=(img * 255).astype(np.uint8))["image"].astype(np.float32) / 255
    cast = 1 + rng.uniform(-0.1, 0.1, 3).astype(np.float32)
    return np.clip(out * cast, 0, 1)


def synthesize(img_u8: np.ndarray, kind: str, severity: float, rng: np.random.Generator,
               method: str = "physics", params: dict | None = None) -> np.ndarray:
    """uint8 RGB in, uint8 RGB out. Depends on the image only (never on the labels)."""
    img = img_u8.astype(np.float32) / 255
    if method == "physics":
        params = params or DEFAULTS
        fn = synth_fog if kind == "fog" else synth_dust
        out = fn(img, severity, rng, params[kind])
    elif method == "albu":
        out = synth_albu(img, severity, rng)
    elif method == "alt":
        out = synth_alt(img, kind, severity)
    else:
        raise ValueError(method)
    return (out * 255 + 0.5).astype(np.uint8)


def color_stats(img: np.ndarray) -> np.ndarray:
    """(contrast, saturation, blue - red) on a 160x120 thumbnail, as in dev/01_dataset.md §8."""
    a = img.astype(np.float32) / 255 if img.dtype == np.uint8 else img.astype(np.float32)
    a = cv2.resize(a, (160, 120), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255
    return np.array([a.std(), hsv[..., 1].mean(), a[..., 2].mean() - a[..., 0].mean()])


class WeatherAug:
    """Training augmentation: with probability p, apply Fog or Dust at a random severity.
    Called on the full-resolution image before the albumentations pipeline, because the depth
    estimate needs the whole frame. The mask argument is accepted for the dataset interface only.

    v4 options (dev/e04_implementation.md §5.2-§5.3), used when the sampler passes progress t:
      p_schedule:          [[t, p], ...] replaces p
      severity_schedule:   [[t, s_max], ...] upper end of the severity range (physics)
      method: fda          low-frequency amplitude from real degraded test images (donors list,
                           ordered mild -> dense); difficulty_schedule = share of donors in use
    """

    def __init__(self, cfg, root: str | None = None, cache_dir: str | None = None):
        self.p = cfg.get("p", 0.0)
        self.kinds = list(cfg.get("kinds", KINDS))
        self.severity = tuple(cfg.get("severity", (1, 5)))
        self.method = cfg.get("method", "physics")
        self.params = load_params(cfg.get("calib"))
        self.p_schedule = cfg.get("p_schedule")
        self.severity_schedule = cfg.get("severity_schedule")
        self.difficulty_schedule = cfg.get("difficulty_schedule")
        self.donors = None
        if self.method == "fda":
            from src.data.degradation import load_degraded
            from src.data.fda import FDADonors
            self.beta = tuple(cfg.beta)
            self.donors = FDADonors(root, load_degraded(cfg.donors)["ids"], max(self.beta), cache_dir)
        self.rng = None

    def __call__(self, image, mask, index, t=None):
        from src.data.sampler import interp
        if self.rng is None:
            # created lazily inside each DataLoader worker (seeded by worker_init_fn)
            self.rng = np.random.default_rng(np.random.randint(2 ** 31))
        p = interp(self.p_schedule, t) if self.p_schedule is not None and t is not None else self.p
        if self.rng.random() >= p:
            return image, False
        if self.method == "fda":
            from src.data.fda import fda_transfer
            frac = interp(self.difficulty_schedule, t) if self.difficulty_schedule is not None and t is not None else 1.0
            d = int(self.rng.integers(max(1, int(round(frac * len(self.donors))))))
            out = fda_transfer(image.astype(np.float32) / 255, self.donors.amps[d], self.rng.uniform(*self.beta))
            return (out * 255 + 0.5).astype(np.uint8), True
        lo, hi = self.severity
        if self.severity_schedule is not None and t is not None:
            hi = max(lo, interp(self.severity_schedule, t))
        kind = self.kinds[self.rng.integers(len(self.kinds))]
        s = self.rng.uniform(lo, hi)
        return synthesize(image, kind, s, self.rng, self.method, self.params), True


class FixedWeather:
    """Adverse-Val: deterministic synthesis per image index, identical for every model and run."""

    def __init__(self, kind: str, severity: float, method: str = "physics", calib: str | None = None):
        self.kind, self.severity, self.method = kind, severity, method
        self.params = load_params(calib)

    def __call__(self, image, mask, index, t=None):
        seed = zlib.crc32(f"{index}-{self.kind}-{self.severity}-{self.method}".encode())
        rng = np.random.default_rng(seed)
        return synthesize(image, self.kind, self.severity, rng, self.method, self.params), True
