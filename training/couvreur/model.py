"""Compact 1-class stride-4 ResNet-18 FPN center+box detector for Couvreur headwords."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

STRIDE = 4
TARGET_WIDTH = 1024
PITCH = 36.0  # Nominal Couvreur headword size in pixels at TARGET_WIDTH=1024.
FORMAT = "couvreur-headword-v1"


def _conv(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class CouvreurHeadwordDetector(nn.Module):
    """Single-class headword detector: outputs [center_logit, dx, dy, w, h] at stride 4."""

    def __init__(self, *, pretrained: bool = False) -> None:
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.backbone = nn.ModuleList(
            [
                nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
                net.layer2,
                net.layer3,
                net.layer4,
            ]
        )
        self.lateral = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in (64, 128, 256, 512))
        self.output = nn.Sequential(_conv(64, 64), _conv(64, 64), nn.Conv2d(64, 5, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        levels = []
        for block, lateral in zip(self.backbone, self.lateral, strict=True):
            x = block(x)
            levels.append(lateral(x))
        pyramid = levels.pop()
        for local in reversed(levels):
            pyramid = local + F.interpolate(pyramid, size=local.shape[2:], mode="nearest")
        out = self.output(pyramid).float()
        return torch.cat([out[:, :3], F.softplus(out[:, 3:5])], dim=1)
