from pathlib import Path

import numpy as np
import pytest
import torch

from src.engine.ensemble_tune import fit, mix, probs_stats, weight_grid
from src.config import load_config
from src.postprocess.presence import image_stats

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path, name, encoder_lr_mult", [("configs/v6/e12a_40ep.yaml", "unet", 1.0),
                                                         ("configs/v6/e10_40ep.yaml", "segformer", 0.2)])
def test_40ep_configs(path, name, encoder_lr_mult):
    cfg = load_config(str(ROOT / path))
    assert cfg.model.name == name
    assert cfg.train.epochs == 40 and cfg.train.lr == 3e-4
    assert cfg.train.encoder_lr_mult == encoder_lr_mult
    assert cfg.train.time_budget_hours * 3600 > 40 * 260        # 40 epochs fit at the measured speed


def test_weight_grid():
    grid = weight_grid(3, 10)
    assert len(grid) == 66 and np.allclose(grid.sum(1), 1) and (grid >= 0).all()


def test_probs_stats_matches_image_stats():
    torch.manual_seed(0)
    probs = torch.rand(16, 40, 60).softmax(0)
    gt = torch.randint(0, 16, (40, 60)).numpy()
    fast, slow = probs_stats(probs, gt), image_stats(probs.log().numpy(), gt)
    assert (fast["pred_area"] == slow["pred_area"]).all()
    assert (fast["gt_present"] == slow["gt_present"]).all()
    assert np.allclose(fast["iou_raw"], slow["iou_raw"])
    assert np.allclose(fast["mean_prob"], slow["mean_prob"], atol=1e-5)


def _fold_data(w_good, n=40):
    """Candidate w_good removes a false class correctly; other candidates keep the same stats."""
    rng = np.random.default_rng(0)
    area = np.zeros((3, n, 16), np.int64)
    mean_prob = np.zeros((3, n, 16), np.float32)
    iou = np.ones((3, n, 16))
    area[:, :, 0], mean_prob[:, :, 0] = 1000, 0.9
    iou[:, :, 0] = 0.8
    iou[:, :, 1] = 0.5
    area[:, :, 1], mean_prob[:, :, 1] = 500, 0.8
    gt = np.zeros((n, 16), bool)
    gt[:, :2] = True
    iou[w_good, :, 1] = 0.7 + rng.random(n) * 0.01
    return {"pred_area": area, "mean_prob": mean_prob, "iou_raw": iou, "gt_present": gt}


def test_fit_picks_the_best_weights_and_ignores_held_out_fold():
    data = {0: _fold_data(1), 1: _fold_data(1), 2: _fold_data(2)}
    assert fit(data, 3)["w"] == 1
    assert fit({k: v for k, v in data.items() if k != 0}, 3)["w"] in (1, 2)
    assert fit({2: data[2]}, 3)["w"] == 2       # only the given folds matter
    assert fit({0: _fold_data(0)}, 3, first=0)["w"] == 0
    tied = {0: {k: np.broadcast_to(v[0], v.shape) if k != "gt_present" else v for k, v in _fold_data(0).items()}}
    assert fit(tied, 3, first=2)["w"] == 2      # ties go to the first candidate


def test_weighted_mix():
    p = torch.stack([torch.ones(1, 2, 1, 1) * x for x in (0.2, 0.8)])
    assert torch.allclose(mix(p, [0.25, 0.75]), torch.full((1, 2, 1, 1), 0.65))
