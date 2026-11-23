"""Model construction and padding-aware inference."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

# unet / unetplusplus decode to full resolution; segformer predicts at 1/4 and upsamples (v5, E10);
# dpt reassembles the tokens of a timm ViT (patch 16) at strides 4-32 and fuses them (v9, E50)
ARCHS = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "segformer": smp.Segformer, "dpt": smp.DPT}


class SegModel(nn.Module):
    """Wraps an smp model so that forward() always returns
    {"logits": B x C x H x W, "presence": B x C logits or None}.

    The optional presence head (v2, E44) is smp's classification head on the deepest
    encoder feature: global average pooling, dropout, linear layer to C outputs."""

    def __init__(self, net: nn.Module, has_presence: bool, input_scale: float = 1.0):
        super().__init__()
        self.net = net
        self.has_presence = has_presence
        # v9 (E54): forward_padded upscales full images by this factor before the model and resizes the
        # logits back; forward() itself never rescales (training crops are already upscaled by the transform)
        self.input_scale = float(input_scale)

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
    """Build the network named in cfg.model: decoder (unet / segformer / dpt ...) on a pretrained
    encoder (timm or smp name), with 16 output classes and optional presence head."""
    m = cfg.model
    if m.name not in ARCHS:
        raise ValueError(f"unknown model {m.name!r}")
    presence = bool(m.get("presence_head", False))
    # smp adds an image-level classification head when aux_params is given (E44 presence head)
    aux = {"classes": m.num_classes, "pooling": "avg", "dropout": 0.2, "activation": None} if presence else None
    net = ARCHS[m.name](encoder_name=m.encoder, encoder_weights=m.pretrained, classes=m.num_classes,
                        aux_params=aux)
    if m.get("grad_checkpointing", False):
        # v9: recompute encoder activations in backward to fit large timm encoders in memory
        net.encoder.model.set_grad_checkpointing(True)
    return SegModel(net, presence, cfg.input.get("scale") or 1.0)


def encoder_parameters(model: nn.Module):
    """(encoder params, other params), used for a separate encoder learning rate."""
    enc = list(model.encoder.parameters()) if hasattr(model, "encoder") else []
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    return enc, rest


def forward_padded(model: nn.Module, images: torch.Tensor, multiple: int = 32) -> dict:
    """Reflect-pad H and W up to a multiple of `multiple` (600 -> 608), run the model,
    and crop the logits back, so full-resolution images are never resized.

    Models built with input.scale != 1 (v9, E54) see the image upscaled by that factor (bilinear, then
    padded); their logits are resized back (bilinear), so callers always get the input size."""
    size = images.shape[-2:]
    scale = getattr(model, "input_scale", 1.0)
    if scale != 1.0:
        images = F.interpolate(images, scale_factor=scale, mode="bilinear", align_corners=False)
    h, w = images.shape[-2:]
    # pad only at the bottom/right so that cropping [:h, :w] restores the original pixel grid
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        images = F.pad(images, (0, pw, 0, ph), mode="reflect")
    out = model(images)
    out["logits"] = out["logits"][..., :h, :w]
    if scale != 1.0:
        out["logits"] = F.interpolate(out["logits"].float(), size=size, mode="bilinear", align_corners=False)
    return out


TTA_OPS = ("hflip",)        # plus upscaling ops "x<scale>", e.g. "x1.25" (v7)


def tta_scales(tta) -> list[float]:
    """The upscaling factors of the "x<scale>" ops in tta (v7); every other op must be in TTA_OPS."""
    scales, unknown = [], []
    for op in tta or ():
        if op in TTA_OPS:
            continue
        try:
            scales.append(float(op[1:]))
            if not op.startswith("x") or scales[-1] <= 0:
                raise ValueError
        except ValueError:
            unknown.append(op)
    if unknown:
        raise ValueError(f"unknown TTA op(s): {sorted(unknown)}")
    return scales


def forward_tta(model: nn.Module, images: torch.Tensor, multiple: int = 32, tta=None) -> dict:
    """forward_padded, optionally averaged with test-time augmentations (E40).

    With TTA the softmax probabilities are averaged and "logits" holds log(mean probability),
    so softmax / argmax / the presence filter see the averaged distribution. An "x<scale>" op (v7)
    adds the image upscaled by that factor (bilinear), with its own hflip when "hflip" is given;
    its probabilities are resized back to the input size. The presence logits only use scale 1."""
    out = forward_padded(model, images, multiple)
    if not tta:
        return out
    # average softmax probabilities (not logits) over the original and the augmented views
    scales = tta_scales(tta)
    probs, n = out["logits"].float().softmax(1), 1
    if "hflip" in tta:
        # predict the mirrored image and mirror the prediction back before averaging
        flipped = forward_padded(model, images.flip(-1), multiple)
        probs = probs + flipped["logits"].float().softmax(1).flip(-1)
        if out["presence"] is not None:
            out["presence"] = (out["presence"].float() + flipped["presence"].float()) / 2
        n += 1
    size = images.shape[-2:]
    for s in scales:
        big = F.interpolate(images, scale_factor=s, mode="bilinear", align_corners=False)
        for flip in ([False, True] if "hflip" in tta else [False]):
            p = forward_padded(model, big.flip(-1) if flip else big, multiple)["logits"].float().softmax(1)
            p = F.interpolate(p.flip(-1) if flip else p, size=size, mode="bilinear", align_corners=False)
            probs, n = probs + p, n + 1
    out["logits"] = (probs / n).clamp_min(1e-8).log()
    return out
