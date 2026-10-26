import torch
from segmentation_models_pytorch.losses import LovaszLoss

from src.losses.seg_losses import LovaszAll, presence_targets


def _out_with_absent_class(prob_absent: float):
    """Batch of 1, 4x4 image, GT all class 0; the model puts `prob_absent` on class 5."""
    logits = torch.full((1, 16, 4, 4), -10.0)
    logits[:, 0] = 2.0
    logits[:, 5, 0, 0] = 2.0 + torch.log(torch.tensor(prob_absent / (1 - prob_absent)))
    return {"logits": logits, "presence": None}, torch.zeros(1, 4, 4, dtype=torch.long)


def test_lovasz_all_penalizes_absent_class_but_smp_default_does_not():
    low, masks = _out_with_absent_class(0.1)
    high, _ = _out_with_absent_class(0.9)
    ours = LovaszAll()
    assert ours(high, masks) > ours(low, masks) + 1e-3
    smp_present = LovaszLoss("multiclass", per_image=True)
    # smp's LovaszLoss only scores classes present in the GT (class 0 here); the absent class 5
    # changes it only through class 0's own probability, far less than ours.
    gap_smp = smp_present(high["logits"], masks) - smp_present(low["logits"], masks)
    gap_ours = ours(high, masks) - ours(low, masks)
    assert gap_ours > gap_smp


def test_presence_targets_match_crop_content():
    masks = torch.zeros(2, 8, 8, dtype=torch.long)
    masks[0, :2] = 3
    masks[1] = 15
    t = presence_targets(masks)
    assert t.shape == (2, 16)
    assert t[0].nonzero().flatten().tolist() == [0, 3]
    assert t[1].nonzero().flatten().tolist() == [15]
