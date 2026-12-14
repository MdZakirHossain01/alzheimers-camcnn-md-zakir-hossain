"""Attention masks and Grad-CAM. Qualitative only, not evidence of anatomical reasoning."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _normalise(maps: torch.Tensor) -> torch.Tensor:
    low = maps.amin(dim=(2, 3), keepdim=True)
    high = maps.amax(dim=(2, 3), keepdim=True)
    return (maps - low) / (high - low + 1e-8)


def grad_cam(model, x: torch.Tensor, layer, class_index: torch.Tensor | None = None):
    """Return (cam [N,1,H,W] in [0,1], probabilities) for a prepared input batch."""
    model.eval()
    store = {}

    def hook(_module, _inputs, output):
        output.retain_grad()
        store["features"] = output

    handle = layer.register_forward_hook(hook)
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)["logits"]
        chosen = logits.argmax(1) if class_index is None else class_index
        model.zero_grad(set_to_none=True)
        logits.gather(1, chosen[:, None]).sum().backward()
        features = store["features"]
        weights = features.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * features).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
    finally:
        handle.remove()
    return _normalise(cam).detach(), torch.softmax(logits, 1).detach()


@torch.no_grad()
def attention_map(model, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    mask = model(x)["mask"]
    if mask is None:
        raise ValueError("model has no attention mask")
    return F.interpolate(mask.float(), size=x.shape[2:], mode="bilinear", align_corners=False)
