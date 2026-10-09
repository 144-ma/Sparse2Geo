from __future__ import annotations
import torch
from torch import nn


class RegionQualityCNN(nn.Module):
    def __init__(self, in_channels: int = 2, use_class_id: bool = False) -> None:
        super().__init__()
        if in_channels != 2 or use_class_id:
            raise ValueError("Only the final Raw + local SDF model is supported")
        self.use_class_id = False
        self.features = nn.Sequential(
            self.block(in_channels, 16),
            nn.MaxPool3d(2),
            self.block(16, 32),
            nn.MaxPool3d(2),
            self.block(32, 64),
            nn.MaxPool3d(2),
            self.block(64, 128),
            nn.AdaptiveAvgPool3d(1),
        )
        head_channels = 128
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(head_channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    @staticmethod
    def block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self, x: torch.Tensor, class_id: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = self.features(x).flatten(1)
        return torch.sigmoid(self.regressor(features).squeeze(1))
