"""Albumentations pipelines.

Only augmentations that keep the 1-4 px label fragments intact are enabled by default:
no down-scaling, no vertical flip, small hue shifts and no grayscale (dev/00_implementation_plan.md §0.1).
Validation/test images are not resized; they are padded to a multiple of 32 at inference time.
With input.scale != 1 (v9, E54) training images are upscaled by that factor before the crop (masks with
nearest neighbour); at inference forward_padded applies the same factor (src/models/factory.py).
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(cfg, split: str, clean_target: bool = False) -> A.Compose:
    """clean_target: add an image target "clean" that receives exactly the same transform (E25)."""
    # every split: ImageNet mean/std normalization, then HWC uint8 -> CHW float tensor
    norm = [A.Normalize(mean=cfg.input.mean, std=cfg.input.std), ToTensorV2()]
    extra = {"additional_targets": {"clean": "image"}} if clean_target else {}
    if split in ("val", "test"):
        return A.Compose(norm, **extra)        # no resizing or cropping: full 800x600 image
    if split != "train":
        raise ValueError(split)

    # ---- training: geometric transforms (applied to image and mask together) ----
    aug = cfg.augment
    ops = []
    # optional upscaling (1.5x for the E54 fine-tuning; disabled otherwise), interpolation=1 = bilinear for
    # the image, Albumentations always uses nearest neighbour for the mask
    base = float(cfg.input.get("scale") or 1.0)
    lo, hi = (base * s for s in (aug.get("scale") or (1.0, 1.0)))
    if (lo, hi) != (1.0, 1.0):
        ops.append(A.RandomScale(scale_limit=(lo - 1.0, hi - 1.0), interpolation=1, p=1.0))
    if aug.get("rotate"):
        ops.append(A.Rotate(limit=aug.rotate, border_mode=0, fill=0, fill_mask=255, p=0.2))
    # random 512x512 crop at native resolution (padding with ignore label 255 only if the image is smaller)
    h, w = cfg.input.train_crop
    ops += [
        A.PadIfNeeded(min_height=h, min_width=w, border_mode=0, fill=0, fill_mask=255),
        A.RandomCrop(height=h, width=w),
    ]
    # horizontal flip only; a vertical flip would put the sky at the bottom
    if aug.get("hflip"):
        ops.append(A.HorizontalFlip(p=aug.hflip))
    # ---- training: photometric transforms (image only) ----
    if aug.get("brightness_contrast"):
        bc = aug.brightness_contrast
        ops.append(A.RandomBrightnessContrast(brightness_limit=bc.limit, contrast_limit=bc.limit, p=bc.p))
    if aug.get("hue_sat_val"):
        hsv = aug.hue_sat_val
        ops.append(A.HueSaturationValue(hue_shift_limit=hsv.hue, sat_shift_limit=hsv.sat,
                                        val_shift_limit=hsv.val, p=hsv.p))
    # augment.weather is applied by the dataset before this pipeline (src/data/weather.py)
    return A.Compose(ops + norm, **extra)
