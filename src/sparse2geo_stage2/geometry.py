from __future__ import annotations
from typing import Any
import numpy as np
from scipy.ndimage import distance_transform_edt


def crop_slices(
    center: tuple[int, int, int], shape: tuple[int, int, int]
) -> tuple[slice, slice, slice]:
    half = tuple(value // 2 for value in shape)
    return tuple(
        slice(coordinate - radius, coordinate + radius)
        for coordinate, radius in zip(center, half)
    )  # type: ignore[return-value]


def mask_to_sdf(mask: np.ndarray, clip: float) -> np.ndarray:
    inside = distance_transform_edt(mask)
    outside = distance_transform_edt(~mask)
    return np.clip(inside - outside, -clip, clip).astype(np.float32)


def semantic_metrics(
    prediction: np.ndarray, gt: np.ndarray, class_id: int
) -> dict[str, Any]:
    predicted = prediction == class_id
    target = gt == class_id
    predicted_voxels = int(np.count_nonzero(predicted))
    target_voxels = int(np.count_nonzero(target))
    overlap = int(np.count_nonzero(predicted & target))
    denominator = predicted_voxels + target_voxels
    if denominator <= 0:
        raise ValueError("Source-class semantic Dice has a zero denominator")
    union = predicted_voxels + target_voxels - overlap
    return {
        "semantic_dice": float(2 * overlap / denominator),
        "semantic_iou": float(overlap / union) if union else 0.0,
        "semantic_precision": (
            float(overlap / predicted_voxels) if predicted_voxels else 0.0
        ),
        "semantic_recall": float(overlap / target_voxels) if target_voxels else 0.0,
        "prediction_source_voxels": predicted_voxels,
        "gt_source_voxels": target_voxels,
        "overlap_voxels": overlap,
    }


def local_binary_metrics(
    prediction: np.ndarray,
    gt: np.ndarray,
    class_id: int,
    minimum_known_fraction: float,
) -> dict[str, Any]:
    unexpected_gt = set(int(value) for value in np.unique(gt)) - {-1, 0, 1, 2, 3}
    unexpected_prediction = set(int(value) for value in np.unique(prediction)) - {
        -1,
        0,
        1,
        2,
        3,
    }
    if unexpected_gt:
        raise ValueError(
            f"Unexpected GT labels in regional crop: {sorted(unexpected_gt)}"
        )
    if unexpected_prediction:
        raise ValueError(
            f"Unexpected prediction labels in regional crop: {sorted(unexpected_prediction)}"
        )
    valid = gt != -1
    known = int(np.count_nonzero(valid))
    total = int(gt.size)
    known_fraction = float(known / total) if total else 0.0
    predicted_all = prediction == class_id
    predicted = predicted_all & valid
    target = (gt == class_id) & valid
    predicted_voxels = int(np.count_nonzero(predicted))
    target_voxels = int(np.count_nonzero(target))
    overlap = int(np.count_nonzero(predicted & target))
    denominator = predicted_voxels + target_voxels
    evaluable = bool(known_fraction >= minimum_known_fraction and denominator > 0)
    dice = float(2 * overlap / denominator) if evaluable else np.nan
    union = predicted_voxels + target_voxels - overlap
    iou = float(overlap / union) if evaluable and union else np.nan
    precision = (
        float(overlap / predicted_voxels) if evaluable and predicted_voxels else np.nan
    )
    recall = float(overlap / target_voxels) if evaluable and target_voxels else np.nan
    predicted_all_voxels = int(np.count_nonzero(predicted_all))
    return {
        "known_gt_voxels": known,
        "known_gt_fraction": known_fraction,
        "prediction_source_voxels_all": predicted_all_voxels,
        "prediction_source_fraction_all": float(predicted_all_voxels / total),
        "prediction_source_voxels_known_gt": predicted_voxels,
        "gt_source_voxels": target_voxels,
        "overlap_voxels": overlap,
        "semantic_dice": dice,
        "semantic_iou": iou,
        "semantic_precision": precision,
        "semantic_recall": recall,
        "quality_target_evaluable": evaluable,
    }
