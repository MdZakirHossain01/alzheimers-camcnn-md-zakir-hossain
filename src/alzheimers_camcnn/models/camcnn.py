"""Two-stream CAM-CNN ("AlzheimerNet attention model")."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .attention import SpatialConfusionAttention
from .backbones import feature_extractor


def entropy_weights(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Per-sample weights [N, 2] favouring the lower-entropy stream (optional fusion)."""
    confidences = []
    for logits in (logits_a, logits_b):
        log_p = F.log_softmax(logits, dim=1)
        entropy = -(log_p.exp() * log_p).sum(dim=1)
        confidences.append(1.0 - entropy / math.log(logits.shape[1]))
    return torch.softmax(torch.stack(confidences, dim=1), dim=1)


class CAMCNN(nn.Module):
    """Stream 1 carries spatial attention; stream 2 is globally pooled; both are fused."""

    def __init__(self, stream1="vgg16", stream2="resnet34", embed=256, num_classes=4,
                 pretrained=True, attention=True, fusion="sum", mask_init_bias=0.0):
        super().__init__()
        if fusion not in {"sum", "entropy"}:
            raise ValueError("fusion must be 'sum' or 'entropy'")
        self.features1, channels1 = feature_extractor(stream1, pretrained)
        self.features2, channels2 = feature_extractor(stream2, pretrained)
        self.reduce1 = nn.Sequential(
            nn.Conv2d(channels1, embed, 1), nn.BatchNorm2d(embed), nn.ReLU())
        self.reduce2 = nn.Sequential(
            nn.Conv2d(channels2, embed, 1), nn.BatchNorm2d(embed), nn.ReLU())
        self.attention = SpatialConfusionAttention(mask_init_bias) if attention else None
        self.fusion = fusion
        self.head1 = nn.Linear(embed, num_classes)
        self.head2 = nn.Linear(embed, num_classes)
        self.head = nn.Linear(embed, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        a1 = self.reduce1(self.features1(x))
        a2 = self.reduce2(self.features2(x))
        mask = None
        if self.attention is not None:
            a1, mask = self.attention(a1)
        z1, z2 = a1.mean(dim=(2, 3)), a2.mean(dim=(2, 3))
        aux1, aux2 = self.head1(z1), self.head2(z2)
        if self.fusion == "entropy":
            weights = entropy_weights(aux1, aux2)
            fused = 2 * (weights[:, :1] * z1 + weights[:, 1:] * z2)
        else:
            fused = z1 + z2
        return {"logits": self.head(fused), "aux1": aux1, "aux2": aux2, "mask": mask}
