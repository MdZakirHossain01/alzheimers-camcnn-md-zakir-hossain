"""Convolutional backbones exposing feature maps."""

from __future__ import annotations

from torch import nn
from torchvision import models

CHANNELS = {"vgg16": 512, "vgg19": 512, "resnet34": 512, "resnet50": 2048}


def feature_extractor(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Return (module mapping [N,3,H,W] to a feature map, channel count)."""
    if name not in CHANNELS:
        raise ValueError(f"unknown backbone {name!r}")
    weights = "IMAGENET1K_V1" if pretrained else None
    model = getattr(models, name)(weights=weights)
    if name.startswith("vgg"):
        # drop the last max-pool: 8x8 instead of 4x4 maps at 128 px
        features = model.features[:-1]
    else:
        features = nn.Sequential(*list(model.children())[:-2])
    return features, CHANNELS[name]
