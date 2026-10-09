from __future__ import annotations
import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


def norm_raw(raw: np.ndarray) -> np.ndarray:
    values = raw.astype(np.float32)
    (low, high) = np.percentile(values, [1, 99])
    if high <= low:
        (low, high) = (float(values.min()), float(values.max()))
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def norm_sdf(sdf: np.ndarray, clip: float) -> np.ndarray:
    return (np.clip(sdf.astype(np.float32), -clip, clip) / clip).astype(np.float32)


def resize_volume(x: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
    if tuple(x.shape[1:]) == target_shape:
        return x
    return F.interpolate(
        x.unsqueeze(0), size=target_shape, mode="trilinear", align_corners=False
    ).squeeze(0)


def augment_volume(x: torch.Tensor, input_mode: str) -> torch.Tensor:
    for dim in (1, 2, 3):
        if random.random() < 0.5:
            x = torch.flip(x, dims=[dim])
    if "raw" in input_mode and random.random() < 0.8:
        x = x.clone()
        scale = 0.9 + 0.2 * random.random()
        shift = -0.05 + 0.1 * random.random()
        x[0] = torch.clamp(x[0] * scale + shift, 0.0, 1.0)
    return x


class RegionQualityDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        input_mode: str,
        target_shape: tuple[int, int, int],
        sdf_clip: float,
        train: bool,
        preload: bool,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        if input_mode != "raw_local_sdf":
            raise ValueError("Only raw_local_sdf is supported")
        self.input_mode = input_mode
        self.target_shape = target_shape
        self.sdf_clip = sdf_clip
        self.train = train
        self.cache: list[tuple[torch.Tensor, float, int, int] | None] = [None] * len(
            self.frame
        )
        if preload:
            for index in range(len(self.frame)):
                self.cache[index] = self._load(index)

    def __len__(self) -> int:
        return len(self.frame)

    def _load(self, index: int) -> tuple[torch.Tensor, float, int, int]:
        row = self.frame.iloc[index]
        channels: list[np.ndarray] = []
        channels.append(norm_raw(tifffile.imread(str(row["raw_3d_path"]))))
        channels.append(
            norm_sdf(tifffile.imread(str(row["local_sdf_3d_path"])), self.sdf_clip)
        )
        if not channels:
            raise ValueError(f"Unsupported empty input mode: {self.input_mode}")
        x = torch.from_numpy(np.stack(channels, axis=0)).float()
        x = resize_volume(x, self.target_shape)
        return (
            x,
            float(row["quality_target"]),
            int(row["source_class_id"]),
            int(index),
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float, int, int]:
        item = self.cache[index]
        if item is None:
            item = self._load(index)
        (x, quality, class_id, row_index) = item
        x = x.clone()
        if self.train:
            x = augment_volume(x, self.input_mode)
        return (x, quality, class_id, row_index)
