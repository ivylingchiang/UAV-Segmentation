"""v8 (E31): teacher ensemble -> student distillation with online teachers (00_implementation_plan.md §12.4).

The teachers are frozen checkpoints of other architectures; each training step runs them on the same
augmented crop as the student, averages their tempered softmax with the ensemble weights, and the student
adds T^2 * KL(teacher || student) to its usual CE + Lovasz loss. Soft labels are not cached: at full
resolution they would take about 30 GB (e07_implementation.md §1.1).

Leakage: the student of fold f is validated on fold f, so every teacher must also have been trained with
fold f held out (same split). `load_teachers` enforces this with the same check as `train.init_from`.

Config:
    distill:
      weight: 1.0                                   # alpha; the GT loss keeps weight 1
      t: 2.0                                        # temperature (low T: smoothing is not a benefit, §0.1.2 #9)
      members: configs/v7/ensemble_members.json     # {arch: {fold: "config.yaml:best.pt"}}
      teachers: {B4: 0.3, SegFormer: 0.3, ConvNeXt: 0.4}
      warmup_epochs: 0                              # optional: alpha ramps linearly from 0 over these epochs
"""
import json

import torch
import torch.nn as nn

from src.config import load_config
from src.engine.common import autocast
from src.models.factory import build_model


def distill_weight(cfg) -> float:
    d = cfg.get("distill")
    return float(d.weight) if d else 0.0


def distill_ramp(cfg, epochs_done: float) -> float:
    """Multiplier on alpha after `epochs_done` (fractional) epochs; 1 without `distill.warmup_epochs` (E31)."""
    warmup = float(cfg.distill.get("warmup_epochs", 0) or 0)
    return 1.0 if warmup <= 0 else min(1.0, epochs_done / warmup)


def resolve_teachers(cfg, fold: int) -> list[tuple[str, str, float]]:
    """(config path, checkpoint path, weight) of each teacher for this fold."""
    d = cfg.distill
    with open(d.members) as f:
        members = json.load(f)
    out = []
    for arch, w in d.teachers.items():
        if arch not in members:
            raise KeyError(f"distill.teachers: {arch!r} not in {d.members} ({sorted(members)})")
        spec = members[arch].get(str(fold))
        if spec is None:
            raise KeyError(f"distill: no {arch} teacher for fold {fold} in {d.members}")
        cfg_path, ckpt = spec.split(":", 1)
        out.append((cfg_path, ckpt, float(w)))
    if not out or sum(w for *_, w in out) <= 0:
        raise ValueError("distill.teachers needs at least one positive weight")
    return out


class TeacherEnsemble(nn.Module):
    """Frozen models; probs() returns the weighted mean of softmax(logits / t)."""

    def __init__(self, models: list[nn.Module], weights: list[float], amp: list[bool]):
        super().__init__()
        self.models = nn.ModuleList(models).eval()
        total = sum(weights)
        self.weights = [w / total for w in weights]
        self.amp = amp
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)                 # BatchNorm / dropout stay in eval mode

    @torch.no_grad()
    def probs(self, images: torch.Tensor, t: float) -> torch.Tensor:
        out = None
        for m, w, amp in zip(self.models, self.weights, self.amp):
            with autocast(images.device, amp):
                logits = m(images)["logits"]
            p = (logits.float() / t).softmax(1) * w
            out = p if out is None else out + p
        return out


def load_teachers(cfg, fold: int, device, log=None) -> TeacherEnsemble:
    from src.engine.train import check_init_compat
    models, weights, amp = [], [], []
    for cfg_path, ckpt_path, w in resolve_teachers(cfg, fold):
        tcfg = load_config(cfg_path, ["model.pretrained=null"])
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        check_init_compat(ckpt, cfg, fold, ckpt_path, what="distill teacher")
        model = build_model(tcfg)
        model.load_state_dict(ckpt.get("ema") or ckpt["model"])
        models.append(model)
        weights.append(w)
        amp.append(bool(tcfg.train.amp))
        if log:
            log.info(f"distill teacher {tcfg.exp_name} (w {w}): {ckpt_path} "
                     f"(epoch {ckpt.get('epoch')}, val {ckpt.get('best')})")
    return TeacherEnsemble(models, weights, amp).to(device)
