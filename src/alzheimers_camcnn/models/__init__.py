"""Model factory."""

from __future__ import annotations

from torch import nn

from .baselines import CNNAttention, TorchvisionClassifier
from .camcnn import CAMCNN

MODEL_NAMES = ["vgg16", "vgg19", "resnet", "cnn_attention", "camcnn"]


def build_model(name: str, camcnn_cfg: dict, pretrained: bool = True) -> nn.Module:
    if name == "camcnn":
        return CAMCNN(
            stream1=camcnn_cfg["stream1_backbone"],
            stream2=camcnn_cfg["stream2_backbone"],
            embed=camcnn_cfg["embed_channels"],
            pretrained=pretrained and camcnn_cfg["pretrained"],
            attention=camcnn_cfg["attention"],
            fusion=camcnn_cfg["fusion"],
            mask_init_bias=camcnn_cfg["mask_init_bias"],
        )
    if name == "cnn_attention":
        return CNNAttention("vgg16", pretrained=pretrained)
    backbones = {"vgg16": "vgg16", "vgg19": "vgg19", "resnet": "resnet50"}
    if name not in backbones:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return TorchvisionClassifier(backbones[name], pretrained=pretrained)
