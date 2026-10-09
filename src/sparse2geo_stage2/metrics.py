#!/usr/bin/env python3
"""Shared metrics and validation helpers for regional quality regression."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


SOURCE_CLASSES = (1, 2, 3)
PRIMARY_LOW_QUALITY_THRESHOLD = 0.90
SEVERE_LOW_QUALITY_THRESHOLD = 0.80


def as_bool(series: pd.Series) -> pd.Series:
    """Parse a strict boolean column written by pandas/CSV."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    unknown = sorted(set(normalized) - {"true", "false"})
    if unknown:
        raise ValueError(f"Invalid boolean values: {unknown}")
    return normalized.eq("true")


def finite_float(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2 or np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return None
    result = spearmanr(y_true, y_pred)
    return finite_float(float(result.statistic))


def low_quality_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    review_fraction: float = 0.10,
) -> dict[str, Any]:
    low = y_true < threshold
    risk = 1.0 - y_pred
    positives = int(np.count_nonzero(low))
    prevalence = float(positives / len(low)) if len(low) else 0.0
    if positives and positives < len(low):
        auroc = finite_float(float(roc_auc_score(low.astype(int), risk)))
        auprc = finite_float(float(average_precision_score(low.astype(int), risk)))
    else:
        auroc = None
        auprc = None

    review_count = max(1, int(math.ceil(len(low) * review_fraction))) if len(low) else 0
    reviewed = np.argsort(-risk, kind="stable")[:review_count]
    captured = int(np.count_nonzero(low[reviewed])) if review_count else 0
    precision = float(captured / review_count) if review_count else 0.0
    recall = float(captured / positives) if positives else None
    lift = float(precision / prevalence) if prevalence else None
    return {
        "threshold": float(threshold),
        "positives": positives,
        "prevalence": prevalence,
        "risk_auroc": auroc,
        "risk_auprc": auprc,
        "review_fraction": float(review_fraction),
        "review_count": review_count,
        "review_captured_positives": captured,
        "review_precision": precision,
        "review_recall": recall,
        "review_lift": lift,
    }


def quality_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_ids: np.ndarray,
) -> dict[str, Any]:
    """Compute continuous quality and review-prioritization metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 1.0)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    if not (len(y_true) == len(y_pred) == len(class_ids)) or not len(y_true):
        raise ValueError("Quality metric arrays must be non-empty and equally sized")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Quality metric arrays contain non-finite values")
    if set(np.unique(class_ids)) != set(SOURCE_CLASSES):
        raise ValueError(
            f"Metrics require source classes 1/2/3, found {sorted(np.unique(class_ids))}"
        )

    absolute = np.abs(y_true - y_pred)
    squared = np.square(y_true - y_pred)
    per_class: dict[str, Any] = {}
    class_mae: list[float] = []
    class_rmse: list[float] = []
    class_spearman: list[float] = []
    for class_id in SOURCE_CLASSES:
        selected = class_ids == class_id
        true_class = y_true[selected]
        pred_class = y_pred[selected]
        mae = float(np.mean(np.abs(true_class - pred_class)))
        rmse = float(np.sqrt(np.mean(np.square(true_class - pred_class))))
        rho = safe_spearman(true_class, pred_class)
        class_mae.append(mae)
        class_rmse.append(rmse)
        if rho is not None:
            class_spearman.append(rho)
        per_class[f"class{class_id}"] = {
            "regions": int(np.count_nonzero(selected)),
            "target_mean": float(np.mean(true_class)),
            "prediction_mean": float(np.mean(pred_class)),
            "mae": mae,
            "rmse": rmse,
            "spearman": rho,
            "low_quality_0p90": low_quality_metrics(
                true_class, pred_class, PRIMARY_LOW_QUALITY_THRESHOLD
            ),
            "severe_quality_0p80": low_quality_metrics(
                true_class, pred_class, SEVERE_LOW_QUALITY_THRESHOLD
            ),
        }

    return {
        "regions": int(len(y_true)),
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(squared))),
        "spearman": safe_spearman(y_true, y_pred),
        "macro_class_mae": float(np.mean(class_mae)),
        "macro_class_rmse": float(np.mean(class_rmse)),
        "macro_class_spearman": (
            float(np.mean(class_spearman)) if class_spearman else None
        ),
        "low_quality_0p90": low_quality_metrics(
            y_true, y_pred, PRIMARY_LOW_QUALITY_THRESHOLD
        ),
        "severe_quality_0p80": low_quality_metrics(
            y_true, y_pred, SEVERE_LOW_QUALITY_THRESHOLD
        ),
        "per_class": per_class,
    }


def prediction_table(
    frame: pd.DataFrame, predictions: np.ndarray, model_name: str,
) -> pd.DataFrame:
    required = {"stage2_id", "volume_id", "split", "source_class_id", "quality_target"}
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"Prediction table input is missing columns: {missing}")
    if len(frame) != len(predictions):
        raise ValueError("Prediction count does not match dataframe rows")
    result = frame[
        ["stage2_id", "volume_id", "split", "source_class_id", "quality_target"]
    ].copy()
    result["model_name"] = str(model_name)
    result["predicted_quality"] = np.clip(
        np.asarray(predictions, dtype=float), 0.0, 1.0
    )
    result["absolute_error"] = np.abs(
        result["quality_target"].astype(float) - result["predicted_quality"]
    )
    result["true_low_quality_0p90"] = result["quality_target"].astype(float) < 0.90
    result["true_severe_quality_0p80"] = result["quality_target"].astype(float) < 0.80
    return result
