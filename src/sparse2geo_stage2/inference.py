"""Quality inference without targets, then separate evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import Dataset, DataLoader
from .model import RegionQualityCNN
from .dataset import norm_raw, norm_sdf, resize_volume
from .metrics import quality_metrics
from .data import load_pool, IDENTITY
from .io import fresh_output, write_json, read_json


class InferenceDataset(Dataset):
    def __init__(self, frame, shape, clip):
        self.frame = frame.reset_index(drop=True)
        self.shape = tuple(shape)
        self.clip = clip

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        r = self.frame.iloc[index]
        raw = norm_raw(tifffile.imread(r.raw_3d_path))
        sdf = norm_sdf(tifffile.imread(r.local_sdf_3d_path), self.clip)
        x = resize_volume(torch.from_numpy(np.stack([raw, sdf])).float(), self.shape)
        return x, int(r.source_class_id), index


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if (
        ckpt.get("input_mode") != "raw_local_sdf"
        or ckpt.get("use_class_id") is not False
    ):
        raise ValueError("Checkpoint is not the final Raw + local SDF model")
    model = RegionQualityCNN().to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    return model, ckpt


@torch.no_grad()
def predict(pool, checkpoint, out_dir, batch_size=8, num_workers=0, device=None):
    pool = Path(pool).resolve()
    frame, summary = load_pool(pool)
    cfg = summary["config"]
    if checkpoint is None:
        raise ValueError("A checkpoint is required for inference")
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("Invalid DataLoader settings")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint, device)
    if (
        list(ckpt["target_shape"]) != cfg["input_shape"]
        or ckpt["sdf_clip"] != cfg["sdf_clip"]
    ):
        raise ValueError("Checkpoint geometry differs from the prepared input pool")
    loader = DataLoader(
        InferenceDataset(frame, ckpt["target_shape"], ckpt["sdf_clip"]),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    model.eval()
    values = np.empty(len(frame), dtype=np.float64)
    seen = np.zeros(len(frame), bool)
    for x, cid, indices in loader:
        values[indices.numpy()] = model(x.to(device), cid.to(device)).cpu().numpy()
        seen[indices.numpy()] = True
    if not seen.all():
        raise ValueError("Missing predictions")
    with fresh_output(out_dir) as (work, final):
        result = frame[IDENTITY].copy()
        result["predicted_quality"] = values
        result.to_csv(work / "predictions.csv", index=False)
        write_json(
            work / "prediction_summary.json",
            dict(
                checkpoint=str(Path(checkpoint).resolve()),
                rows=len(frame),
                input_mode="raw_local_sdf",
                use_class_id=False,
            ),
        )
    return final


def evaluate(predictions_path, targets_dir, out_dir):
    predictions = pd.read_csv(predictions_path)
    target = pd.read_csv(Path(targets_dir) / "dataset.csv")
    if set(IDENTITY + ["predicted_quality"]) - set(predictions):
        raise ValueError("Prediction table is missing required columns")
    if set(IDENTITY + ["quality_target"]) - set(target):
        raise ValueError("Target table is missing required columns")
    if predictions.stage2_id.duplicated().any() or target.stage2_id.duplicated().any():
        raise ValueError("Duplicate region IDs in predictions or targets")
    frame = predictions.merge(
        target[IDENTITY + ["quality_target"]],
        on=IDENTITY,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    if len(frame) != len(target):
        raise ValueError("Prediction/target identities differ")
    metrics = quality_metrics(
        frame.quality_target.to_numpy(),
        frame.predicted_quality.to_numpy(),
        frame.source_class_id.to_numpy(),
    )
    with fresh_output(out_dir) as (work, final):
        frame.to_csv(work / "evaluated_predictions.csv", index=False)
        write_json(work / "metrics.json", metrics)
    return final
