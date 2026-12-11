"""PyTorch models for the multimodal crop-classification benchmark."""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES


class TemporalCNN1D(nn.Module):
    """1D convolutions over the 12-month temporal axis.

    ``[B, C, 12]`` -> three Conv1d blocks -> global average pooling.
    """

    def __init__(self, in_channels: int, conv_channels: List[int],
                 kernel_size: int = 5, dropout: float = 0.2):
        super().__init__()
        layers, cin = [], in_channels
        for cout in conv_channels:
            layers += [
                nn.Conv1d(cin, cout, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            ]
            cin = cout
        self.conv = nn.Sequential(*layers)

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_t)
        return h.mean(dim=2)


class CropClassifier(nn.Module):
    """CNN 1D classifier over temporal features and an optional static vector."""

    def __init__(self, config, in_channels: int, n_static: int,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = TemporalCNN1D(in_channels, config.conv_channels,
                                      config.kernel_size, config.dropout)
        self.head = nn.Sequential(
            nn.Linear(config.conv_channels[-1] + n_static, config.fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.fc_hidden, num_classes),
        )

    def forward(self, x_t: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.backbone(x_t), x_s], dim=1))


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017)."""

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", None if alpha is None else alpha.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


class SpectralTemporalCNN2D(nn.Module):
    """2D convolutions over the spectral-temporal plane ``[1, C, 12]``."""

    def __init__(self, in_channels: int,
                 conv_channels: Sequence[int] = (64, 128, 256),
                 kernel_size: int = 5, dropout: float = 0.2):
        super().__init__()
        layers, cin = [], 1
        pad = kernel_size // 2
        for i, cout in enumerate(conv_channels):
            layers += [
                nn.Conv2d(cin, cout, kernel_size, padding=pad),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            ]
            if i < len(conv_channels) - 1:
                layers += [nn.MaxPool2d(2)]
            layers += [nn.Dropout(dropout)]
            cin = cout
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        return h.mean(dim=(2, 3))


class CropClassifier2D(nn.Module):
    """Classification head over the 2D spectral-temporal backbone."""

    def __init__(self, config, in_channels: int, n_static: int,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = SpectralTemporalCNN2D(
            in_channels, config.conv_channels, config.kernel_size,
            config.dropout)
        self.head = nn.Sequential(
            nn.Linear(config.conv_channels[-1] + n_static, config.fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.fc_hidden, num_classes),
        )

    def forward(self, x_t: torch.Tensor, x_s: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x_t.unsqueeze(1))
        return self.head(torch.cat([feat, x_s], dim=1))
