"""Model construction and padding-aware inference."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

# unet / unetplusplus decode to full resolution; segformer predicts at 1/4 and upsamples (v5, E10)
ARCHS = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "segformer": smp.Segformer}


class SegModel(nn.Module):
    """Wraps an smp model so that forward() always returns
    {"logits": B x C x H x W, "presence": B x C logits or None}.

    The optional presence head (v2, E44) is smp's classification head on the deepest
    encoder feature: global average pooling, dropout, linear layer to C outputs."""

    def __init__(self, net: nn.Module, has_presence: bool):
        super().__init__()
        self.net = net
        self.has_presence = has_presence

    @property
    def encoder(self):
        return self.net.encoder

    def forward(self, x):
        out = self.net(x)
        if self.has_presence:
            logits, presence = out
            return {"logits": logits, "presence": presence}
        return {"logits": out, "presence": None}

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # E01 checkpoints were saved from the bare smp model (keys without the "net." prefix).
        if not any(k.startswith("net.") for k in state_dict):
            state_dict = {f"net.{k}": v for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def build_model(cfg) -> SegModel:
    m = cfg.model
    if m.name not in ARCHS:
        raise ValueError(f"unknown model {m.name!r}")
    presence = bool(m.get("presence_head", False))
    aux = {"classes": m.num_classes, "pooling": "avg", "dropout": 0.2, "activation": None} if presence else None
    net = ARCHS[m.name](encoder_name=m.encoder, encoder_weights=m.pretrained, classes=m.num_classes,
                        aux_params=aux)
    return SegModel(net, presence)


def encoder_parameters(model: nn.Module):
    """(encoder params, other params), used for a separate encoder learning rate."""
    enc = list(model.encoder.parameters()) if hasattr(model, "encoder") else []
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    return enc, rest


def forward_padded(model: nn.Module, images: torch.Tensor, multiple: int = 32) -> dict:
    """Reflect-pad H and W up to a multiple of `multiple` (600 -> 608), run the model,
    and crop the logits back, so full-resolution images are never resized."""
    h, w = images.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        images = F.pad(images, (0, pw, 0, ph), mode="reflect")
    out = model(images)
    out["logits"] = out["logits"][..., :h, :w]
    return out


TTA_OPS = ("hflip",)


def forward_tta(model: nn.Module, images: torch.Tensor, multiple: int = 32, tta=None) -> dict:
    """forward_padded, optionally averaged with test-time augmentations (E40).

    With TTA the softmax probabilities are averaged and "logits" holds log(mean probability),
    so softmax / argmax / the presence filter see the averaged distribution."""
    out = forward_padded(model, images, multiple)
    if not tta:
        return out
    unknown = set(tta) - set(TTA_OPS)
    if unknown:
        raise ValueError(f"unknown TTA op(s): {sorted(unknown)}")
    probs, n = out["logits"].float().softmax(1), 1
    if "hflip" in tta:
        flipped = forward_padded(model, images.flip(-1), multiple)
        probs = probs + flipped["logits"].float().softmax(1).flip(-1)
        if out["presence"] is not None:
            out["presence"] = (out["presence"].float() + flipped["presence"].float()) / 2
        n += 1
    out["logits"] = (probs / n).clamp_min(1e-8).log()
    return out
