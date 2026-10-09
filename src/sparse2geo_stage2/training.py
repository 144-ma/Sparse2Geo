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
from .model import RegionQualityCNN
from .dataset import RegionQualityDataset
from .metrics import prediction_table, quality_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-csv", type=Path, required=True)
    parser.add_argument("--dataset-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--huber-beta", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-depth", type=int, default=32)
    parser.add_argument("--target-height", type=int, default=96)
    parser.add_argument("--target-width", type=int, default=96)
    parser.add_argument("--sdf-clip", type=float, default=16.0)
    parser.add_argument(
        "--expected-volume-ids",
        default="c1,c2,c3",
        help="Comma-separated development volume IDs required in the dataset.",
    )
    parser.add_argument(
        "--forbidden-test-volume-id",
        default="c4",
        help="Held-out volume ID that must not occur in the training CSV.",
    )
    parser.add_argument("--no-preload", action="store_true")
    parser.set_defaults(input_mode="raw_local_sdf", use_class_id=False)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for (key, value) in vars(args).items()
    }


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, frame: pd.DataFrame, device: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    predictions = np.empty(len(frame), dtype=np.float64)
    seen = np.zeros(len(frame), dtype=bool)
    for (x, _, class_id, row_index) in loader:
        pred = model(x.to(device), class_id.to(device)).cpu().numpy()
        indices = row_index.numpy().astype(int)
        predictions[indices] = pred
        seen[indices] = True
    if not seen.all():
        raise ValueError(
            f"Validation prediction missed {int(np.count_nonzero(~seen))} rows"
        )
    metrics = quality_metrics(
        frame["quality_target"].astype(float).to_numpy(),
        predictions,
        frame["source_class_id"].astype(int).to_numpy(),
    )
    return (metrics, prediction_table(frame, predictions, "neural_regressor"))


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("Epochs, patience and batch size must be positive")
    if args.huber_beta <= 0 or args.sdf_clip <= 0:
        raise ValueError("Huber beta and SDF clip must be positive")
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = load_json(args.dataset_summary.resolve())
    if not summary.get("passed") or int(summary.get("c4_rows_used", -1)) != 0:
        raise ValueError(
            "Regional quality dataset contains test rows or failed validation"
        )
    if bool(summary.get("teacher_student_used", True)):
        raise ValueError("Quality dataset unexpectedly reports teacher/student use")
    data = pd.read_csv(args.dataset_csv.resolve())
    required = {"stage2_id", "volume_id", "split", "source_class_id", "quality_target"}
    required.add("raw_3d_path")
    required.add("local_sdf_3d_path")
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"Quality dataset is missing columns: {missing}")
    expected_volume_ids = {
        value.strip() for value in args.expected_volume_ids.split(",") if value.strip()
    }
    if not expected_volume_ids:
        raise ValueError("--expected-volume-ids must not be empty")
    observed_volume_ids = set(data["volume_id"].astype(str))
    if observed_volume_ids != expected_volume_ids:
        raise ValueError(
            f"Training dataset volume mismatch: expected={sorted(expected_volume_ids)}, observed={sorted(observed_volume_ids)}"
        )
    if args.forbidden_test_volume_id in observed_volume_ids:
        raise ValueError("Held-out test volume leaked into the training dataset")
    if set(data["split"].astype(str)) != {"train", "val"}:
        raise ValueError("Training dataset must contain train/val only")
    if set(data["source_class_id"].astype(int)) != {1, 2, 3}:
        raise ValueError("Training dataset must contain source classes 1/2/3")
    if data["quality_target"].isna().any():
        raise ValueError("Training dataset contains missing quality targets")
    if not data["quality_target"].astype(float).between(0.0, 1.0).all():
        raise ValueError("Quality target outside [0,1]")
    train = data[data["split"].astype(str).eq("train")].reset_index(drop=True)
    val = data[data["split"].astype(str).eq("val")].reset_index(drop=True)
    if train.empty or val.empty:
        raise ValueError("Both train and validation splits are required")
    target_shape = (args.target_depth, args.target_height, args.target_width)
    datasets = {
        "train": RegionQualityDataset(
            train,
            args.input_mode,
            target_shape,
            args.sdf_clip,
            True,
            not args.no_preload,
        ),
        "val": RegionQualityDataset(
            val,
            args.input_mode,
            target_shape,
            args.sdf_clip,
            False,
            not args.no_preload,
        ),
    }
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for (split, dataset) in datasets.items()
    }
    input_channels = 2
    model = RegionQualityCNN(input_channels, args.use_class_id).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    out_dir = args.out_dir.resolve()
    building = Path(str(out_dir) + ".building")
    if out_dir.exists() or building.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir} or {building}")
    building.mkdir(parents=True)
    best_macro_mae = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses: list[float] = []
            for (x, quality, class_id, _) in loaders["train"]:
                x = x.to(device)
                quality = quality.float().to(device)
                class_id = class_id.to(device)
                prediction = model(x, class_id)
                loss = F.smooth_l1_loss(prediction, quality, beta=args.huber_beta)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            (val_metrics, _) = evaluate(model, loaders["val"], val, device)
            macro_mae = float(val_metrics["macro_class_mae"])
            scheduler.step(macro_mae)
            row = {
                "epoch": epoch,
                "train_huber_loss": float(np.mean(losses)),
                "val_macro_class_mae": macro_mae,
                "val_mae": float(val_metrics["mae"]),
                "val_rmse": float(val_metrics["rmse"]),
                "val_spearman": val_metrics["spearman"],
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            print(
                f"epoch={epoch:03d} train_huber={row['train_huber_loss']:.6f} val_macro_mae={macro_mae:.6f} val_spearman={row['val_spearman']}",
                flush=True,
            )
            if macro_mae < best_macro_mae - 1e-06:
                best_macro_mae = macro_mae
                best_epoch = epoch
                stale = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "input_mode": args.input_mode,
                        "use_class_id": args.use_class_id,
                        "target_shape": target_shape,
                        "sdf_clip": args.sdf_clip,
                        "quality_target": "core_semantic_dice",
                        "source_classes": [1, 2, 3],
                        "seed": args.seed,
                    },
                    building / "best_region_quality_model.pt",
                )
            else:
                stale += 1
            if stale >= args.patience:
                print(f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
                break
        pd.DataFrame(history).to_csv(building / "training_history.csv", index=False)
        checkpoint = torch.load(
            building / "best_region_quality_model.pt",
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state"])
        (val_metrics, val_predictions) = evaluate(model, loaders["val"], val, device)
        model_name = "raw_local_sdf"
        val_predictions["model_name"] = model_name
        val_predictions.to_csv(
            building / "validation_quality_predictions.csv", index=False
        )
        train[
            ["stage2_id", "volume_id", "split", "source_class_id", "quality_target"]
        ].to_csv(building / "train_rows.csv", index=False)
        val[
            ["stage2_id", "volume_id", "split", "source_class_id", "quality_target"]
        ].to_csv(building / "validation_rows.csv", index=False)
        result = {
            "passed": True,
            "args": serializable_args(args),
            "task": "unified fixed-region segmentation-quality regression",
            "input_mode": args.input_mode,
            "use_class_id": bool(args.use_class_id),
            "quality_target": "central-core class-conditional local semantic Dice",
            "source_class_is_prediction_target": False,
            "teacher_student_used": False,
            "pseudo_labels_used": False,
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "best_epoch": int(best_epoch),
            "best_val_macro_class_mae": float(best_macro_mae),
            "val": val_metrics,
            "c4_rows_used": 0,
            "c4_data_read": False,
            "development_volume_ids": sorted(expected_volume_ids),
            "forbidden_test_volume_id": args.forbidden_test_volume_id,
            "forbidden_test_rows_used": 0,
            "test_evaluated_during_training": False,
            "errors": [],
        }
        (building / "metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        building.rename(out_dir)
    except Exception:
        if building.exists():
            shutil.rmtree(building)
        raise
    print(json.dumps(result, indent=2), flush=True)
    print("REGIONAL QUALITY REGRESSION PASSED; TEST NOT EVALUATED", flush=True)
