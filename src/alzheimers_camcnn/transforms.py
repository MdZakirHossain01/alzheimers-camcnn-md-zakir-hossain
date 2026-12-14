"""GPU batch transforms. Augmentation exists only in the training path."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def augment(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Random affine (shift, shear, rotation, zoom) and flips on [N, 1, H, W] in [0, 1]."""
    n = x.shape[0]

    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, device=x.device) * 2 - 1) * limit

    angle = uniform(math.radians(cfg["rotation_deg"]))
    shear = uniform(math.radians(cfg["shear_deg"]))
    scale = 1 + uniform(cfg["zoom"])
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = torch.cos(angle) * scale
    theta[:, 0, 1] = -torch.sin(angle + shear) * scale
    theta[:, 1, 0] = torch.sin(angle) * scale
    theta[:, 1, 1] = torch.cos(angle + shear) * scale
    theta[:, 0, 2] = uniform(2 * cfg["shift"])
    theta[:, 1, 2] = uniform(2 * cfg["shift"])
    if cfg.get("horizontal_flip"):
        theta[:, :, 0] *= (torch.randint(0, 2, (n, 1), device=x.device) * 2 - 1).float()
    if cfg.get("vertical_flip"):
        theta[:, :, 1] *= (torch.randint(0, 2, (n, 1), device=x.device) * 2 - 1).float()
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def normalise(x: torch.Tensor) -> torch.Tensor:
    """Grayscale [N, 1, H, W] to ImageNet-normalised 3 channels (fixed, nothing fitted)."""
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


def prepare(batch: torch.Tensor, cfg: dict | None = None) -> torch.Tensor:
    """uint8 [N, H, W] to model input. Pass ``cfg`` only for training batches."""
    x = batch.unsqueeze(1).float() / 255.0
    if cfg is not None:
        x = augment(x, cfg)
    return normalise(x)
