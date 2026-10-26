import logging
from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.engine.train import build_scheduler, fit_epochs_to_budget

ROOT = Path(__file__).resolve().parents[1]


def _opt():
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)


@pytest.mark.parametrize("epoch_seconds, expected", [(100.0, 30), (360.0, 26), (1e9, 1)])
def test_time_budget_shortens_schedule(epoch_seconds, expected):
    cfg = load_config(str(ROOT / "configs/v5/e12a_unet_convnext_tiny.yaml"))     # 30 epochs, 2.6 h
    steps = 10
    opt = _opt()
    sched = build_scheduler(cfg, opt, steps)
    for _ in range(steps):                                                       # one epoch done
        opt.step()
        sched.step()
    new = fit_epochs_to_budget(cfg, opt, sched, steps, epoch_seconds, logging.getLogger("t"))
    assert cfg.train.epochs == expected
    # the rebuilt schedule continues from the same step as a fresh schedule of the new length
    ref_opt = _opt()
    ref = build_scheduler(cfg, ref_opt, steps)
    for _ in range(steps):
        ref_opt.step()
        ref.step()
    assert new.last_epoch == steps
    assert opt.param_groups[0]["lr"] == pytest.approx(ref_opt.param_groups[0]["lr"])


def test_v5_configs_build():
    from src.models.factory import build_model
    for name in ("e10_segformer_b2", "e12a_unet_convnext_tiny"):
        cfg = load_config(str(ROOT / f"configs/v5/{name}.yaml"), ["model.pretrained=null"])
        out = build_model(cfg).eval()(torch.randn(2, 3, 64, 96))
        assert out["logits"].shape == (2, 16, 64, 96)
