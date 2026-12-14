"""Spatial confusion attention (paper section IV.A-C)."""

from __future__ import annotations

import torch
from torch import nn


class SpatialConfusionAttention(nn.Module):
    """M = max_c(A); M_b = sigmoid(Ws2 * tanh(Ws1 * M)); output A * M_b."""

    def __init__(self, init_bias: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 1, kernel_size=1)
        self.conv2 = nn.Conv2d(1, 1, kernel_size=1)
        # start near an identity-like response so the mask is neither empty nor saturated
        nn.init.constant_(self.conv1.weight, 1.0)
        nn.init.constant_(self.conv1.bias, -1.0)
        nn.init.constant_(self.conv2.weight, 2.0)
        nn.init.constant_(self.conv2.bias, init_bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heatmap = features.amax(dim=1, keepdim=True)
        mask = torch.sigmoid(self.conv2(torch.tanh(self.conv1(heatmap))))
        return features * mask, mask
