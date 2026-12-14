"""VGG16, VGG19, ResNet-50 and a single-stream CNN+Attention baseline."""

from __future__ import annotations

import torch
from torch import nn

from .attention import SpatialConfusionAttention
from .backbones import feature_extractor


class TorchvisionClassifier(nn.Module):
    """Backbone, global average pooling, dropout, linear head."""

    def __init__(self, backbone: str, num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        self.features, channels = feature_extractor(backbone, pretrained)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(channels, num_classes))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head(self.features(x).mean(dim=(2, 3))), "mask": None}


class CNNAttention(nn.Module):
    def __init__(self, backbone="vgg16", num_classes=4, pretrained=True, embed=256):
        super().__init__()
        self.features, channels = feature_extractor(backbone, pretrained)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, embed, 1), nn.BatchNorm2d(embed), nn.ReLU())
        self.attention = SpatialConfusionAttention()
        self.head = nn.Linear(embed, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        attended, mask = self.attention(self.reduce(self.features(x)))
        return {"logits": self.head(attended.mean(dim=(2, 3))), "mask": mask}
