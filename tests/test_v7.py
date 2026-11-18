from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.models.factory import build_model, forward_padded

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path, encoder, epochs, sec_per_epoch", [
    ("configs/v7/e12b_convnext_small.yaml", "tu-convnext_small", 40, 400),   # estimate: ~1.6x ConvNeXt-Tiny
    ("configs/v7/e12a_60ep.yaml", "tu-convnext_tiny", 60, 260),             # measured in v6: 241-250 s
])
def test_v7_configs(path, encoder, epochs, sec_per_epoch):
    cfg = load_config(str(ROOT / path))
    assert cfg.model.name == "unet" and cfg.model.encoder == encoder
    assert cfg.train.epochs == epochs and cfg.train.lr == 3e-4 and cfg.train.encoder_lr_mult == 1.0
    assert cfg.loss.lovasz_all == 0.5
    assert cfg.train.time_budget_hours * 3600 > epochs * sec_per_epoch
    assert cfg.train.time_budget_hours < 9          # a Kaggle session stops at 12 h


def test_convnext_small_full_resolution():
    cfg = load_config(str(ROOT / "configs/v7/e12b_convnext_small.yaml"), ["model.pretrained=null"])
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = forward_padded(model, torch.rand(1, 3, 75, 100))
    assert out["logits"].shape == (1, 16, 75, 100)


def test_tta_scales():
    from src.models.factory import tta_scales
    assert tta_scales(["hflip", "x1.25", "x1.5"]) == [1.25, 1.5]
    assert tta_scales(["hflip"]) == [] and tta_scales(None) == []
    for bad in (["vflip"], ["x"], ["xabc"], ["x-1"], ["1.25"]):
        with pytest.raises(ValueError):
            tta_scales(bad)


def test_scale_probs_mean_matches_forward_tta():
    """The arms of ensemble_tune average per-scale probabilities; this must equal forward_tta with all scales."""
    from src.engine.ensemble_tune import scale_probs
    from src.models.factory import forward_tta
    cfg = load_config(str(ROOT / "configs/e01_unet_r34.yaml"), ["model.pretrained=null", "train.amp=false"])
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    images = torch.rand(2, 3, 60, 80)
    with torch.no_grad():
        ref = forward_tta(model, images, 32, ["hflip", "x1.25", "x1.5"])["logits"].exp()
        mean = sum(scale_probs(model, cfg, images, s, torch.device("cpu")) for s in (1.0, 1.25, 1.5)) / 3
    assert ref.shape == (2, 16, 60, 80)
    assert torch.allclose(ref, mean, atol=1e-5)
