"""Shared runtime helpers: device selection, autocast, EMA, checkpoints."""
import copy
import contextlib
from pathlib import Path

import torch


def get_device() -> torch.device:
    """CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, enabled):
    """fp16 autocast on CUDA only (bf16 with train.amp: bf16, v9); MPS and CPU run in fp32 for numerical safety."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16 if enabled == "bf16" else torch.float16)
    return contextlib.nullcontext()


class ModelEMA:
    """Exponential moving average of model weights (buffers are copied).

    The decay ramps up as min(decay, (1 + n) / (10 + n)) so that early evaluations are not
    dominated by the random initial weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        # ema = d * ema + (1 - d) * current for float tensors; integer buffers (e.g. BN counters) are copied
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def save_checkpoint(path: Path, **state) -> None:
    """Write to a temporary file and rename it, so an interrupted save never corrupts the checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_inference_model(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> torch.nn.Module:
    """Load EMA weights (falls back to raw weights) for evaluation/prediction."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("ema") or ckpt["model"])
    return model.to(device).eval()
