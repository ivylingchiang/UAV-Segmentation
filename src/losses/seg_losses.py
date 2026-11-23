"""Segmentation losses built from a weighted registry, e.g. loss: {ce: 1.0, lovasz_all: 0.5, presence_bce: 0.2}.

Every term takes the model output dict {"logits", "presence"} and the label mask.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.losses.lovasz import _lovasz_softmax

from src.constants import NUM_CLASSES

IGNORE_INDEX = 255          # unlabeled pixels: crop padding and left-out pseudo-label pixels (real masks are 0-15)


def presence_targets(masks: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """B x H x W labels -> B x C float targets: 1 if class c occurs in the (cropped) mask."""
    flat = masks.flatten(1)
    return torch.stack([(flat == c).any(1) for c in range(num_classes)], dim=1).float()


class CrossEntropy(nn.Module):
    """Pixel-wise cross-entropy averaged over all labeled pixels of the batch (dense, stable gradients)."""

    def forward(self, out, masks):
        return F.cross_entropy(out["logits"], masks, ignore_index=IGNORE_INDEX)


class LovaszAll(nn.Module):
    """Per-image Lovasz-Softmax over *all* classes.

    smp's LovaszLoss always uses classes="present", which ignores classes absent from the
    ground truth and therefore never penalizes predicting them. With classes="all", an absent
    class predicted with high probability contributes a large error, matching the official
    metric where such a prediction turns that class's IoU from 1 into 0."""

    def forward(self, out, masks):
        # softmax in fp32; per_image=True computes the loss for each image and averages,
        # as the official metric averages per image
        probs = out["logits"].float().softmax(1)
        return _lovasz_softmax(probs, masks, classes="all", per_image=True, ignore=IGNORE_INDEX)


class PresenceBCE(nn.Module):
    """E44: binary cross-entropy of the image-level presence head (not used by the final models)."""

    def forward(self, out, masks):
        if out.get("presence") is None:
            raise ValueError("presence_bce requires model.presence_head: true")
        return F.binary_cross_entropy_with_logits(out["presence"].float(), presence_targets(masks))


def consistency_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, masks: torch.Tensor,
                   t: float = 1.0) -> torch.Tensor:
    """E25: KL(teacher || student) per pixel, averaged over labeled pixels and scaled by t^2.
    The teacher sees the clean crop, the student the same crop with synthetic weather."""
    return kd_kl(student_logits, F.softmax(teacher_logits.float() / t, 1), masks, t)


def kd_kl(student_logits: torch.Tensor, teacher_probs: torch.Tensor, masks: torch.Tensor,
          t: float = 1.0) -> torch.Tensor:
    """KL(teacher || student) per pixel, averaged over labeled pixels and scaled by t^2 (Hinton et al.).
    teacher_probs are already tempered (softmax(logits / t), or a weighted mean of them for an ensemble)."""
    # KL = sum_c p_t * (log p_t - log p_s) at every pixel, then mean over labeled pixels
    log_s = F.log_softmax(student_logits.float() / t, 1)
    p_t = teacher_probs.float()
    kl = (p_t * (p_t.clamp_min(1e-8).log() - log_s)).sum(1)
    valid = (masks != IGNORE_INDEX).float()
    return (kl * valid).sum() / valid.sum().clamp_min(1) * t * t


REGISTRY = {"ce": CrossEntropy, "lovasz_all": LovaszAll, "presence_bce": PresenceBCE}


class WeightedSum(nn.Module):
    """Total loss = sum of weight * term, e.g. 1.0 * CE + 0.5 * Lovasz for all final models."""

    def __init__(self, terms: dict[str, tuple[float, nn.Module]]):
        super().__init__()
        self.weights = {k: w for k, (w, _) in terms.items()}
        self.terms = nn.ModuleDict({k: m for k, (_, m) in terms.items()})

    def forward(self, out: dict, masks: torch.Tensor) -> torch.Tensor:
        return sum(self.weights[k] * m(out, masks) for k, m in self.terms.items())


def build_loss(cfg) -> nn.Module:
    """Build the weighted loss from cfg.loss (term name -> weight); terms with weight 0 are skipped."""
    unknown = set(cfg.loss) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown loss term(s): {sorted(unknown)}")
    terms = {name: (float(w), REGISTRY[name]()) for name, w in cfg.loss.items() if w}
    if not terms:
        raise ValueError("cfg.loss has no active term")
    return WeightedSum(terms)
