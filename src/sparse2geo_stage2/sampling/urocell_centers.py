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

import hashlib

SOURCE_CLASSES = (1, 2, 3)
TEST_ID = "fib1-3-2-1"
DEVELOPMENT_IDS = ("fib1-0-0-0", "fib1-3-3-0", "fib1-4-3-0")


def stable_group_seed(seed: int, *tokens: Any) -> int:
    digest = hashlib.sha256(
        (str(seed) + "|" + "|".join(str(token) for token in tokens)).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def assign_split(
    row: Any, segments: pd.DataFrame, input_shape: tuple[int, int, int],
) -> str | None:
    half_z = input_shape[0] // 2
    center_z = int(row.center_z)
    owners: list[str] = []
    for segment in segments.itertuples(index=False):
        split = str(segment.split)
        if split == "guard":
            continue
        if center_z - half_z >= int(segment.z_start) and center_z + half_z <= int(
            segment.z_end_exclusive
        ):
            owners.append(split)
    if len(owners) > 1:
        raise ValueError(
            f"Candidate belongs to multiple spatial segments: {row.candidate_id}"
        )
    return owners[0] if owners else None


def select_centers(
    atlas: pd.DataFrame,
    plan: pd.DataFrame,
    summary: dict[str, Any],
    input_shape: tuple[int, int, int],
    seed: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    train_quota = {
        str(key): int(value)
        for key, value in summary["train_quota_by_volume_class"].items()
    }
    val_quota = {
        str(key): int(value)
        for key, value in summary["val_quota_by_volume_class"].items()
    }
    for volume_id in DEVELOPMENT_IDS:
        volume = atlas[atlas["volume_id"].astype(str).eq(volume_id)].copy()
        segments = plan[plan["volume_id"].astype(str).eq(volume_id)].copy()
        volume["split"] = [
            assign_split(row, segments, input_shape)
            for row in volume.itertuples(index=False)
        ]
        volume = volume[volume["split"].isin(["train", "val"])].copy()
        for split, quota_map in (("train", train_quota), ("val", val_quota)):
            for class_id in SOURCE_CLASSES:
                quota = quota_map[f"{volume_id}:class{class_id}"]
                candidates = (
                    volume[
                        volume["split"].eq(split)
                        & volume["source_class_id"].astype(int).eq(class_id)
                    ]
                    .sort_values("candidate_id")
                    .reset_index(drop=True)
                )
                if len(candidates) < quota:
                    raise ValueError(
                        f"Insufficient frozen candidates for {volume_id}/{split}/class{class_id}: "
                        f"{len(candidates)}/{quota}"
                    )
                rng = np.random.default_rng(
                    stable_group_seed(seed, volume_id, split, class_id)
                )
                chosen = np.sort(rng.choice(len(candidates), size=quota, replace=False))
                part = candidates.iloc[chosen].copy()
                parts.append(part)
    selected = pd.concat(parts, ignore_index=True)
    selected = selected.sort_values(
        ["split", "source_class_id", "volume_id", "candidate_id"]
    ).reset_index(drop=True)
    selected["stage2_id"] = [
        f"uro_r005_q1648_{split}_{volume_id}_c{int(class_id)}_{index:05d}"
        for index, (split, volume_id, class_id) in enumerate(
            selected[["split", "volume_id", "source_class_id"]].itertuples(
                index=False, name=None
            )
        )
    ]
    if selected["stage2_id"].duplicated().any():
        raise ValueError("Generated duplicate stage2_id values")
    return selected


def integral_image(mask: np.ndarray) -> np.ndarray:
    integral = np.zeros(tuple(value + 1 for value in mask.shape), dtype=np.uint32)
    integral[1:, 1:, 1:] = mask.astype(np.uint32)
    integral = np.cumsum(integral, axis=0, dtype=np.uint32)
    integral = np.cumsum(integral, axis=1, dtype=np.uint32)
    integral = np.cumsum(integral, axis=2, dtype=np.uint32)
    return integral


def box_sums(
    integral: np.ndarray, centers: np.ndarray, half: tuple[int, int, int],
) -> np.ndarray:
    z0, y0, x0 = (centers[:, axis] - half[axis] for axis in range(3))
    z1, y1, x1 = (centers[:, axis] + half[axis] for axis in range(3))
    return (
        integral[z1, y1, x1].astype(np.int64)
        - integral[z0, y1, x1].astype(np.int64)
        - integral[z1, y0, x1].astype(np.int64)
        - integral[z1, y1, x0].astype(np.int64)
        + integral[z0, y0, x1].astype(np.int64)
        + integral[z0, y1, x0].astype(np.int64)
        + integral[z1, y0, x0].astype(np.int64)
        - integral[z0, y0, x0].astype(np.int64)
    )


def candidates_for_class(
    prediction: np.ndarray,
    class_id: int,
    input_shape: tuple[int, int, int],
    grid_stride: tuple[int, int, int],
    minimum_ratio: float,
) -> pd.DataFrame:
    half = tuple(value // 2 for value in input_shape)
    coords = np.argwhere(prediction == class_id)
    if not len(coords):
        return pd.DataFrame()
    valid = np.ones(len(coords), dtype=bool)
    for axis, (radius, size) in enumerate(zip(half, prediction.shape)):
        valid &= coords[:, axis] >= radius
        valid &= coords[:, axis] <= size - radius
    coords = coords[valid]
    if not len(coords):
        return pd.DataFrame()
    integral = integral_image(prediction == class_id)
    counts = box_sums(integral, coords, half)
    ratios = counts.astype(np.float64) / float(np.prod(input_shape))
    keep = ratios >= minimum_ratio
    coords, counts, ratios = coords[keep], counts[keep], ratios[keep]
    if not len(coords):
        return pd.DataFrame()
    grid = coords // np.asarray(grid_stride, dtype=np.int64)
    bases = (
        prediction.shape[1] // grid_stride[1] + 2,
        prediction.shape[2] // grid_stride[2] + 2,
    )
    key = grid[:, 0] * bases[0] * bases[1] + grid[:, 1] * bases[1] + grid[:, 2]
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], -ratios, key))
    sorted_key = key[order]
    first = np.r_[True, sorted_key[1:] != sorted_key[:-1]]
    selected = order[first]
    return pd.DataFrame(
        {
            "source_class_id": int(class_id),
            "center_z": coords[selected, 0].astype(int),
            "center_y": coords[selected, 1].astype(int),
            "center_x": coords[selected, 2].astype(int),
            "grid_z": grid[selected, 0].astype(int),
            "grid_y": grid[selected, 1].astype(int),
            "grid_x": grid[selected, 2].astype(int),
            "source_voxels_input": counts[selected].astype(int),
            "source_fraction_input": ratios[selected].astype(float),
        }
    )


def stable_seed(seed: int, class_id: int) -> int:
    digest = hashlib.sha256(f"{seed}|{TEST_ID}|{class_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)
