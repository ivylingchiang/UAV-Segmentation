"""v2 must keep E01 reproducible: E01 checkpoints (saved before SegModel existed) must load."""
from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.models.factory import build_model, forward_padded

ROOT = Path(__file__).resolve().parents[1]
E01_BEST = ROOT / "outputs/kaggle/e01_fold0/outputs/e01_unet_r34/fold0/best.pt"


def test_e01_config_unchanged():
    cfg = load_config(str(ROOT / "configs/e01_unet_r34.yaml"))
    assert cfg.train.epochs == 40 and cfg.model.encoder == "resnet34"
    assert not cfg.model.presence_head and dict(cfg.loss) == {"ce": 1.0}


def test_presence_head_output_shapes():
    cfg = load_config(str(ROOT / "configs/e44_presence_head.yaml"), ["model.pretrained=null"])
    out = forward_padded(build_model(cfg).eval(), torch.zeros(1, 3, 64, 96))
    assert out["logits"].shape == (1, 16, 64, 96) and out["presence"].shape == (1, 16)


@pytest.mark.skipif(not E01_BEST.exists(), reason="E01 checkpoint not downloaded")
def test_e01_checkpoint_loads_into_segmodel():
    cfg = load_config(str(ROOT / "configs/e01_unet_r34.yaml"), ["model.pretrained=null"])
    model = build_model(cfg)
    ckpt = torch.load(E01_BEST, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["ema"])        # strict: every key must match after prefixing
    out = forward_padded(model.eval(), torch.zeros(1, 3, 600, 800))
    assert out["logits"].shape == (1, 16, 600, 800) and out["presence"] is None
