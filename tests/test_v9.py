from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.engine.common import autocast
from src.models.factory import build_model, forward_padded

ROOT = Path(__file__).resolve().parents[1]
V9 = ["e50_dpt_vitl_dinov3", "e51_unet_convnext_large_dinov3", "e52_unet_convnext_small_dinov3",
      "e53_dpt_vithp_dinov3"]


def test_v9_configs_change_only_the_encoder():
    ref = load_config(str(ROOT / "configs/v7/e12a_60ep.yaml"))
    for name in V9:
        cfg = load_config(str(ROOT / f"configs/v9/{name}.yaml"))
        assert cfg.exp_name == name and "dinov3" in cfg.model.encoder
        assert cfg.train.epochs == 60 and cfg.train.amp == "bf16" and cfg.train.time_budget_hours is None
        assert cfg.loss.to_dict() == ref.loss.to_dict() and cfg.train.batch_size == ref.train.batch_size
        assert cfg.model.name == ("dpt" if "dpt" in name else "unet")


@pytest.mark.parametrize("encoder", ["tu-vit_small_patch16_dinov3.lvd1689m", "tu-convnext_tiny.dinov3_lvd1689m"])
def test_dinov3_models_full_resolution(encoder):
    """DPT (ViT, patch 16) and UNet (ConvNeXt) both return full-resolution logits on the padded 600x800 input."""
    name = "dpt" if "vit" in encoder else "unet"
    cfg = load_config(str(ROOT / "configs/e01_unet_r34.yaml"),
                      [f"model.name={name}", f"model.encoder={encoder}", "model.pretrained=null",
                       "model.grad_checkpointing=true"])
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = forward_padded(model, torch.rand(1, 3, 600, 800))
    assert out["logits"].shape == (1, 16, 600, 800)


def test_bf16_autocast_and_no_scaler():
    assert isinstance(autocast(torch.device("cpu"), "bf16"), type(autocast(torch.device("cpu"), False)))
    if torch.cuda.is_available():
        with autocast(torch.device("cuda"), "bf16"):
            assert torch.get_autocast_dtype("cuda") == torch.bfloat16
    src = (ROOT / "src/engine/train.py").read_text()
    assert 'cfg.train.amp is True' in src             # GradScaler only for fp16
