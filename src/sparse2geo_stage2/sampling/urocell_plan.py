"""Select UroCell Stage-II train/validation Z ownership from predictions only."""
from __future__ import annotations
import argparse
import itertools
import json
import shutil
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import tifffile

SOURCE_CLASSES = (1, 2, 3)
DEVELOPMENT_IDS = ("fib1-0-0-0", "fib1-3-3-0", "fib1-4-3-0")
TEST_ID = "fib1-3-2-1"
CANDIDATE_COLUMNS = (
    "source_class_id",
    "center_z",
    "center_y",
    "center_x",
    "grid_z",
    "grid_y",
    "grid_x",
    "source_voxels_input",
    "source_fraction_input",
)


def empty_candidate_frame() -> pd.DataFrame:
    """Return an empty atlas part with the full downstream schema."""
    return pd.DataFrame(columns=CANDIDATE_COLUMNS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume-spec", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--input-shape", default="16,48,48")
    parser.add_argument("--grid-stride", default="4,12,12")
    parser.add_argument("--min-ratios", default="1:0.15,2:0.03,3:0.03")
    parser.add_argument("--validation-depth", type=int, default=64)
    parser.add_argument("--guard-depth", type=int, default=16)
    parser.add_argument("--validation-start-step", type=int, default=8)
    parser.add_argument("--train-total-per-class", type=int, default=1000)
    parser.add_argument("--val-total-per-class", type=int, default=200)
    parser.add_argument("--train-to-val-ratio", type=int, default=5)
    parser.add_argument("--quota-step", type=int, default=10)
    parser.add_argument("--minimum-val-total-per-class", type=int, default=50)
    return parser.parse_args()


def parse_shape(text: str) -> tuple[int, int, int]:
    values = tuple((int(token.strip()) for token in text.split(",")))
    if len(values) != 3 or any((value <= 0 or value % 2 for value in values)):
        raise ValueError(f"Expected three positive even dimensions, found {text!r}")
    return values


def parse_ratio_map(text: str) -> dict[int, float]:
    result: dict[int, float] = {}
    for item in text.split(","):
        (key, value) = item.split(":", 1)
        result[int(key.strip())] = float(value.strip())
    if set(result) != set(SOURCE_CLASSES):
        raise ValueError("--min-ratios must define classes 1, 2 and 3")
    if any((not 0.0 <= value <= 1.0 for value in result.values())):
        raise ValueError("All minimum ratios must lie in [0,1]")
    return result


def allocate_exact(total: int, keys: tuple[str, ...]) -> dict[str, int]:
    if total <= 0:
        raise ValueError("Per-class totals must be positive")
    (base, remainder) = divmod(total, len(keys))
    return {key: base + int(index < remainder) for (index, key) in enumerate(keys)}


def allocate_balanced_with_capacity(
    total: int, capacities: dict[str, int], keys: tuple[str, ...]
) -> dict[str, int]:
    """Allocate deterministically and as evenly as capacity permits."""
    if sum((capacities.get(key, 0) for key in keys)) < total:
        raise ValueError(f"Total capacity {capacities} cannot fill quota {total}")
    allocation = {key: 0 for key in keys}
    for _ in range(total):
        eligible = [key for key in keys if allocation[key] < capacities.get(key, 0)]
        if not eligible:
            raise ValueError(f"Capacity exhausted while allocating quota {total}")
        chosen = min(eligible, key=lambda key: (allocation[key], keys.index(key)))
        allocation[chosen] += 1
    return allocation


def load_spec(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"volume_id", "role", "prediction_path"}
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"Volume spec missing columns: {missing}")
    selected = frame[frame["role"].astype(str).eq("development")].copy()
    if tuple(selected["volume_id"].astype(str)) != DEVELOPMENT_IDS:
        raise ValueError(
            "Development rows must appear in the configured order: "
            + ", ".join(DEVELOPMENT_IDS)
        )
    return selected


def open_volume(path: Path) -> np.ndarray:
    try:
        return tifffile.memmap(path)
    except ValueError:
        return tifffile.imread(path)


def integral_image(mask: np.ndarray) -> np.ndarray:
    integral = np.zeros(tuple((value + 1 for value in mask.shape)), dtype=np.uint32)
    integral[1:, 1:, 1:] = mask.astype(np.uint32)
    integral = np.cumsum(integral, axis=0, dtype=np.uint32)
    integral = np.cumsum(integral, axis=1, dtype=np.uint32)
    integral = np.cumsum(integral, axis=2, dtype=np.uint32)
    return integral


def box_sums(
    integral: np.ndarray, centers: np.ndarray, half: tuple[int, int, int]
) -> np.ndarray:
    z0 = centers[:, 0] - half[0]
    y0 = centers[:, 1] - half[1]
    x0 = centers[:, 2] - half[2]
    z1 = centers[:, 0] + half[0]
    y1 = centers[:, 1] + half[1]
    x1 = centers[:, 2] + half[2]
    values = (
        integral[z1, y1, x1].astype(np.int64)
        - integral[z0, y1, x1].astype(np.int64)
        - integral[z1, y0, x1].astype(np.int64)
        - integral[z1, y1, x0].astype(np.int64)
        + integral[z0, y0, x1].astype(np.int64)
        + integral[z0, y1, x0].astype(np.int64)
        + integral[z1, y0, x0].astype(np.int64)
        - integral[z0, y0, x0].astype(np.int64)
    )
    return values


def best_candidate_per_grid_cell(
    prediction: np.ndarray,
    class_id: int,
    input_shape: tuple[int, int, int],
    grid_stride: tuple[int, int, int],
    minimum_ratio: float,
) -> pd.DataFrame:
    half = tuple((value // 2 for value in input_shape))
    coords = np.argwhere(prediction == class_id)
    if not len(coords):
        return empty_candidate_frame()
    valid = np.ones(len(coords), dtype=bool)
    for (axis, (radius, size)) in enumerate(zip(half, prediction.shape)):
        valid &= coords[:, axis] >= radius
        valid &= coords[:, axis] <= size - radius
    coords = coords[valid]
    if not len(coords):
        return empty_candidate_frame()
    integral = integral_image(prediction == class_id)
    counts = box_sums(integral, coords, half)
    ratios = counts.astype(np.float64) / float(np.prod(input_shape))
    keep = ratios >= minimum_ratio
    coords = coords[keep]
    counts = counts[keep]
    ratios = ratios[keep]
    if not len(coords):
        return empty_candidate_frame()
    grid = coords // np.asarray(grid_stride, dtype=np.int64)
    key = (
        grid[:, 0]
        * (prediction.shape[1] // grid_stride[1] + 2)
        * (prediction.shape[2] // grid_stride[2] + 2)
        + grid[:, 1] * (prediction.shape[2] // grid_stride[2] + 2)
        + grid[:, 2]
    )
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], -ratios, key))
    sorted_key = key[order]
    first = np.r_[True, sorted_key[1:] != sorted_key[:-1]]
    selected = order[first]
    coords = coords[selected]
    grid = grid[selected]
    counts = counts[selected]
    ratios = ratios[selected]
    del integral
    return pd.DataFrame(
        {
            "source_class_id": class_id,
            "center_z": coords[:, 0].astype(int),
            "center_y": coords[:, 1].astype(int),
            "center_x": coords[:, 2].astype(int),
            "grid_z": grid[:, 0].astype(int),
            "grid_y": grid[:, 1].astype(int),
            "grid_x": grid[:, 2].astype(int),
            "source_voxels_input": counts.astype(int),
            "source_fraction_input": ratios.astype(float),
        }
    )


def split_capacity(
    candidates: pd.DataFrame,
    volume_depth: int,
    validation_start: int,
    validation_depth: int,
    guard_depth: int,
    input_depth: int,
) -> tuple[dict[int, int], dict[int, int]]:
    half = input_depth // 2
    validation_end = validation_start + validation_depth
    left_train_end = validation_start - guard_depth
    right_train_start = validation_end + guard_depth
    z = candidates["center_z"].astype(int)
    val_mask = (z - half >= validation_start) & (z + half <= validation_end)
    train_mask = (z - half >= 0) & (z + half <= left_train_end) | (
        z - half >= right_train_start
    ) & (z + half <= volume_depth)
    train_counts = (
        candidates[train_mask].groupby("source_class_id").size().astype(int).to_dict()
    )
    val_counts = (
        candidates[val_mask].groupby("source_class_id").size().astype(int).to_dict()
    )
    return (
        {class_id: int(train_counts.get(class_id, 0)) for class_id in SOURCE_CLASSES},
        {class_id: int(val_counts.get(class_id, 0)) for class_id in SOURCE_CLASSES},
    )


def main() -> None:
    args = parse_args()
    input_shape = parse_shape(args.input_shape)
    grid_stride = parse_shape(args.grid_stride)
    min_ratios = parse_ratio_map(args.min_ratios)
    if args.validation_depth <= 0 or args.guard_depth < input_shape[0]:
        raise ValueError(
            "Validation depth must be positive and guard depth >= input depth"
        )
    if args.validation_start_step <= 0:
        raise ValueError("Validation start step must be positive")
    if args.train_to_val_ratio <= 0 or args.quota_step <= 0:
        raise ValueError("Training/validation ratio and quota step must be positive")
    if args.minimum_val_total_per_class <= 0:
        raise ValueError("Minimum validation quota must be positive")
    spec = load_spec(args.volume_spec.resolve())
    nominal_train_quota = allocate_exact(args.train_total_per_class, DEVELOPMENT_IDS)
    nominal_val_quota = allocate_exact(args.val_total_per_class, DEVELOPMENT_IDS)
    out_dir = args.out_dir.resolve()
    building = Path(str(out_dir) + ".building")
    if out_dir.exists() or building.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir} or {building}")
    building.mkdir(parents=True)
    atlas_parts: list[pd.DataFrame] = []
    scan_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    selection_records: dict[str, Any] = {}
    options_by_volume: dict[str, list[dict[str, Any]]] = {}
    passed = False
    try:
        for row in spec.itertuples(index=False):
            volume_id = str(row.volume_id)
            prediction_path = Path(str(row.prediction_path)).resolve()
            print(
                f"loading development prediction {volume_id}: {prediction_path}",
                flush=True,
            )
            prediction = np.asarray(open_volume(prediction_path))
            if prediction.ndim != 3 or tuple(prediction.shape) != (256, 256, 256):
                raise ValueError(
                    f"Unexpected prediction shape for {volume_id}: {prediction.shape}"
                )
            volume_parts: list[pd.DataFrame] = []
            for class_id in SOURCE_CLASSES:
                part = best_candidate_per_grid_cell(
                    prediction, class_id, input_shape, grid_stride, min_ratios[class_id]
                )
                part.insert(0, "volume_id", volume_id)
                part.insert(
                    1,
                    "candidate_id",
                    [
                        f"{volume_id}_c{class_id}_g{int(gz):03d}_{int(gy):03d}_{int(gx):03d}"
                        for (gz, gy, gx) in part[
                            ["grid_z", "grid_y", "grid_x"]
                        ].itertuples(index=False, name=None)
                    ],
                )
                volume_parts.append(part)
                print(
                    f"{volume_id} class{class_id}: {len(part)} eligible grid cells",
                    flush=True,
                )
            volume_candidates = pd.concat(volume_parts, ignore_index=True)
            atlas_parts.append(volume_candidates)
            min_start = 0
            max_start = prediction.shape[0] - args.validation_depth
            starts = range(min_start, max_start + 1, args.validation_start_step)
            volume_options: list[dict[str, Any]] = []
            for start in starts:
                (train_counts, val_counts) = split_capacity(
                    volume_candidates,
                    prediction.shape[0],
                    start,
                    args.validation_depth,
                    args.guard_depth,
                    input_shape[0],
                )
                nominal_feasible = all(
                    (
                        train_counts[class_id] >= nominal_train_quota[volume_id]
                        and val_counts[class_id] >= nominal_val_quota[volume_id]
                        for class_id in SOURCE_CLASSES
                    )
                )
                min_val_ratio = min(
                    (
                        val_counts[class_id] / nominal_val_quota[volume_id]
                        for class_id in SOURCE_CLASSES
                    )
                )
                min_train_ratio = min(
                    (
                        train_counts[class_id] / nominal_train_quota[volume_id]
                        for class_id in SOURCE_CLASSES
                    )
                )
                record: dict[str, Any] = {
                    "volume_id": volume_id,
                    "validation_start": int(start),
                    "validation_end_exclusive": int(start + args.validation_depth),
                    "left_guard_start": int(max(0, start - args.guard_depth)),
                    "left_guard_end_exclusive": int(start),
                    "right_guard_start": int(start + args.validation_depth),
                    "right_guard_end_exclusive": int(
                        min(
                            prediction.shape[0],
                            start + args.validation_depth + args.guard_depth,
                        )
                    ),
                    "nominal_train_quota_per_class_for_volume": int(
                        nominal_train_quota[volume_id]
                    ),
                    "nominal_val_quota_per_class_for_volume": int(
                        nominal_val_quota[volume_id]
                    ),
                    "nominal_equal_volume_quota_feasible": bool(nominal_feasible),
                    "minimum_val_capacity_ratio": float(min_val_ratio),
                    "minimum_train_capacity_ratio": float(min_train_ratio),
                }
                for class_id in SOURCE_CLASSES:
                    record[f"train_class{class_id}_capacity"] = train_counts[class_id]
                    record[f"val_class{class_id}_capacity"] = val_counts[class_id]
                scan_rows.append(record)
                volume_options.append(record)
            options_by_volume[volume_id] = volume_options
            del prediction
        combinations: list[dict[str, Any]] = []
        for items in itertools.product(
            *(options_by_volume[volume_id] for volume_id in DEVELOPMENT_IDS)
        ):
            selected_options = dict(zip(DEVELOPMENT_IDS, items))
            total_train = {
                class_id: sum(
                    (
                        int(
                            selected_options[volume_id][
                                f"train_class{class_id}_capacity"
                            ]
                        )
                        for volume_id in DEVELOPMENT_IDS
                    )
                )
                for class_id in SOURCE_CLASSES
            }
            total_val = {
                class_id: sum(
                    (
                        int(
                            selected_options[volume_id][f"val_class{class_id}_capacity"]
                        )
                        for volume_id in DEVELOPMENT_IDS
                    )
                )
                for class_id in SOURCE_CLASSES
            }
            capacity_limited_val = min(
                args.val_total_per_class,
                min(total_val.values()),
                min(total_train.values()) // args.train_to_val_ratio,
                args.train_total_per_class // args.train_to_val_ratio,
            )
            effective_val = capacity_limited_val // args.quota_step * args.quota_step
            effective_train = effective_val * args.train_to_val_ratio
            feasible = effective_val >= args.minimum_val_total_per_class
            combinations.append(
                {
                    "options": selected_options,
                    "feasible": feasible,
                    "minimum_val_capacity_ratio": min(
                        (
                            total_val[class_id] / args.val_total_per_class
                            for class_id in SOURCE_CLASSES
                        )
                    ),
                    "minimum_train_capacity_ratio": min(
                        (
                            total_train[class_id] / args.train_total_per_class
                            for class_id in SOURCE_CLASSES
                        )
                    ),
                    "effective_train_total_per_class": int(effective_train),
                    "effective_val_total_per_class": int(effective_val),
                    "starts": tuple(
                        (
                            int(selected_options[volume_id]["validation_start"])
                            for volume_id in DEVELOPMENT_IDS
                        )
                    ),
                    "total_train": total_train,
                    "total_val": total_val,
                }
            )
        feasible_combinations = [item for item in combinations if item["feasible"]]
        candidates_for_choice = feasible_combinations or combinations
        chosen_combination = sorted(
            candidates_for_choice,
            key=lambda item: (
                -int(item["effective_val_total_per_class"]),
                -float(item["minimum_val_capacity_ratio"]),
                -float(item["minimum_train_capacity_ratio"]),
                item["starts"],
            ),
        )[0]
        passed = bool(chosen_combination["feasible"])
        selection_records = chosen_combination["options"]
        effective_train_total = int(
            chosen_combination["effective_train_total_per_class"]
        )
        effective_val_total = int(chosen_combination["effective_val_total_per_class"])
        train_quota_by_volume_class: dict[str, int] = {}
        val_quota_by_volume_class: dict[str, int] = {}
        if passed:
            for class_id in SOURCE_CLASSES:
                train_capacities = {
                    volume_id: int(
                        selection_records[volume_id][f"train_class{class_id}_capacity"]
                    )
                    for volume_id in DEVELOPMENT_IDS
                }
                val_capacities = {
                    volume_id: int(
                        selection_records[volume_id][f"val_class{class_id}_capacity"]
                    )
                    for volume_id in DEVELOPMENT_IDS
                }
                train_allocation = allocate_balanced_with_capacity(
                    effective_train_total, train_capacities, DEVELOPMENT_IDS
                )
                val_allocation = allocate_balanced_with_capacity(
                    effective_val_total, val_capacities, DEVELOPMENT_IDS
                )
                for volume_id in DEVELOPMENT_IDS:
                    train_quota_by_volume_class[
                        f"{volume_id}:class{class_id}"
                    ] = train_allocation[volume_id]
                    val_quota_by_volume_class[
                        f"{volume_id}:class{class_id}"
                    ] = val_allocation[volume_id]
        for volume_id in DEVELOPMENT_IDS:
            chosen = selection_records[volume_id]
            start = int(chosen["validation_start"])
            val_end = start + args.validation_depth
            left_end = max(0, start - args.guard_depth)
            right_start = min(256, val_end + args.guard_depth)
            if left_end > 0:
                selected_rows.append(
                    {
                        "volume_id": volume_id,
                        "split": "train",
                        "z_start": 0,
                        "z_end_exclusive": left_end,
                    }
                )
            if left_end < start:
                selected_rows.append(
                    {
                        "volume_id": volume_id,
                        "split": "guard",
                        "z_start": left_end,
                        "z_end_exclusive": start,
                    }
                )
            selected_rows.append(
                {
                    "volume_id": volume_id,
                    "split": "val",
                    "z_start": start,
                    "z_end_exclusive": val_end,
                }
            )
            if val_end < right_start:
                selected_rows.append(
                    {
                        "volume_id": volume_id,
                        "split": "guard",
                        "z_start": val_end,
                        "z_end_exclusive": right_start,
                    }
                )
            if right_start < 256:
                selected_rows.append(
                    {
                        "volume_id": volume_id,
                        "split": "train",
                        "z_start": right_start,
                        "z_end_exclusive": 256,
                    }
                )
        atlas = pd.concat(atlas_parts, ignore_index=True).sort_values(
            ["volume_id", "source_class_id", "center_z", "center_y", "center_x"]
        )
        atlas.to_csv(building / "prediction_only_candidate_atlas.csv", index=False)
        pd.DataFrame(scan_rows).to_csv(
            building / "validation_slab_capacity_scan.csv", index=False
        )
        pd.DataFrame(selected_rows).to_csv(
            building / "selected_spatial_plan.csv", index=False
        )
        summary = {
            "passed": bool(passed),
            "task": "prediction-only UroCell Stage-II spatial-plan selection",
            "selection_rule": "enumerate all cross-volume slab combinations; require global per-class capacity for a 5:1 train/validation quota rounded to fixed steps, maximize the supported balanced quota then normalized validation/training capacity, and allocate volume quotas as evenly as available capacity permits",
            "development_volume_ids": list(DEVELOPMENT_IDS),
            "test_volume_id": TEST_ID,
            "test_prediction_opened": False,
            "any_gt_opened": False,
            "test_gt_opened": False,
            "input_shape": list(input_shape),
            "grid_stride": list(grid_stride),
            "minimum_source_fractions": {
                str(key): value for (key, value) in min_ratios.items()
            },
            "validation_depth": int(args.validation_depth),
            "guard_depth": int(args.guard_depth),
            "validation_start_step": int(args.validation_start_step),
            "requested_max_train_total_per_class": int(args.train_total_per_class),
            "requested_max_val_total_per_class": int(args.val_total_per_class),
            "train_to_val_ratio": int(args.train_to_val_ratio),
            "quota_step": int(args.quota_step),
            "minimum_val_total_per_class": int(args.minimum_val_total_per_class),
            "train_total_per_class": effective_train_total,
            "val_total_per_class": effective_val_total,
            "nominal_equal_train_quota_per_volume_class": nominal_train_quota,
            "nominal_equal_val_quota_per_volume_class": nominal_val_quota,
            "train_quota_by_volume_class": train_quota_by_volume_class,
            "val_quota_by_volume_class": val_quota_by_volume_class,
            "selected_global_train_capacity": chosen_combination["total_train"],
            "selected_global_val_capacity": chosen_combination["total_val"],
            "selected": selection_records,
            "candidate_rows": int(len(atlas)),
            "errors": []
            if passed
            else [
                "No cross-volume slab combination reaches the minimum capacity-adaptive quota"
            ],
        }
        (building / "spatial_plan_selection_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        shutil.copy2(args.volume_spec.resolve(), building / "volume_spec_used.csv")
        building.rename(out_dir)
    except Exception:
        if building.exists():
            shutil.rmtree(building)
        raise
    print(json.dumps(summary, indent=2), flush=True)
    if not passed:
        print(
            "UROCELL SPATIAL PLAN FAILED CAPACITY GATE; VALID SCAN RESULT RETAINED",
            flush=True,
        )
    else:
        print(
            "UROCELL SPATIAL PLAN PASSED; NO GT OR TEST PREDICTION OPENED", flush=True
        )


if __name__ == "__main__":
    main()
