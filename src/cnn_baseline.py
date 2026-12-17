"""Compact CIFAR-adapted ResNet, the CNN baseline for comparison with the ViT.

Built from scratch (no pretrained weights). Unlike the ImageNet ResNet, it starts with a
3x3 convolution and has NO max-pool, so the small 32x32 image is not shrunk too early.

    (B, 3, 32, 32)
      -> stem     (B, 64, 32, 32)
      -> stage 1  (B, 64, 32, 32)
      -> stage 2  (B, 128, 16, 16)
      -> stage 3  (B, 256, 8, 8)
      -> average  (B, 256)
      -> linear   (B, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Two 3x3 convolutions plus a residual shortcut: out = relu(F(x) + shortcut(x))."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # If the shape changes, a 1x1 convolution makes the shortcut match
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CIFARResNet(nn.Module):
    """Three stages of residual blocks (about 4.3M parameters with the defaults)."""

    def __init__(self, num_classes: int = 100, blocks_per_stage: int = 3, width: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.stage1 = self._make_stage(width, width, blocks_per_stage, stride=1)
        self.stage2 = self._make_stage(width, width * 2, blocks_per_stage, stride=2)
        self.stage3 = self._make_stage(width * 2, width * 4, blocks_per_stage, stride=2)
        self.head = nn.Linear(width * 4, num_classes)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, n: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_ch, out_ch, stride)]
        layers += [BasicBlock(out_ch, out_ch) for _ in range(n - 1)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage3(self.stage2(self.stage1(x)))  # (B, 256, 8, 8)
        x = x.mean(dim=(2, 3))  # global average pooling -> (B, 256)
        return self.head(x)