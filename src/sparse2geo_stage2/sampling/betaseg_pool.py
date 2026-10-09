"""Build the revised C1/C2/C3 train-val and C4 test Stage-II patch pool.

The manifest has one row per spatial segment. Candidate selection uses only the
raw volume and the frozen Stage-I prediction. Voxelwise GT, when supplied, is
read only after candidates have been fixed and is used solely to derive audit
and evaluation labels.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import distance_transform_edt

VALID_PREDICTION_LABELS = {-1, 0, 1, 2, 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a multi-volume class1/class2/class3 Stage-II patch pool."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--class-ids", default="1,2,3")
    parser.add_argument("--samples-per-split", default="train:1000,val:200,test:200")
    parser.add_argument("--patch-shape", default="32,96,96")
    parser.add_argument(
        "--sampling-envelope-shape",
        default="",
        help="Optional even Z,Y,X envelope used only to restrict candidate centres. Use 96,96,96 to give all planned patch shapes the same eligible centre domain. The actual saved crop still uses --patch-shape.",
    )
    parser.add_argument(
        "--prediction-valid-border",
        default="0,32,32",
        help="Invalid Stage-I prediction border in Z,Y,X. The full crop and optional sampling envelope must remain inside this valid region.",
    )
    parser.add_argument("--min-ratios", default="1:0.15,2:0.03,3:0.03")
    parser.add_argument(
        "--min-valid-fraction",
        type=float,
        default=0.0,
        help="Optional coverage filter. The canonical old-rule pool uses 0 and records coverage without rejecting crops merely because they contain -1.",
    )
    parser.add_argument("--grid-stride", default="8,24,24")
    parser.add_argument("--sdf-clip", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tries-factor", type=int, default=500)
    parser.add_argument(
        "--output-csv", default="stage2_simple_class123_patch_crops.csv"
    )
    return parser.parse_args()


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_shape(text: str) -> tuple[int, int, int]:
    values = parse_int_list(text)
    if len(values) != 3 or any((v <= 0 or v % 2 for v in values)):
        raise ValueError(
            f"Patch/grid shape must contain three positive even integers: {text}"
        )
    return tuple(values)


def parse_nonnegative_triplet(text: str, name: str) -> tuple[int, int, int]:
    values = parse_int_list(text)
    if len(values) != 3 or any((v < 0 for v in values)):
        raise ValueError(f"{name} must contain three non-negative integers: {text}")
    return tuple(values)


def parse_int_map(text: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in text.split(","):
        (key, value) = item.split(":")
        result[key.strip()] = int(value)
    return result


def parse_float_map(text: str) -> dict[int, float]:
    result: dict[int, float] = {}
    for item in text.split(","):
        (key, value) = item.split(":")
        result[int(key)] = float(value)
    return result


def resolve_manifest_path(value: object, base: Path) -> Path | None:
    if value is None or pd.isna(value) or (not str(value).strip()):
        return None
    path = Path(str(value).strip())
    return path if path.is_absolute() else (base / path).resolve()


def safe_id(value: object) -> str:
    text = re.sub("[^A-Za-z0-9_-]+", "_", str(value).strip())
    if not text:
        raise ValueError(f"Invalid empty volume_id derived from {value!r}")
    return text


def allocate_exact(total: int, row_indices: list[int]) -> dict[int, int]:
    if total < 0 or not row_indices:
        raise ValueError(f"Cannot allocate total={total} across rows={row_indices}")
    (base, remainder) = divmod(total, len(row_indices))
    return {idx: base + int(pos < remainder) for (pos, idx) in enumerate(row_indices)}


def mask_to_sdf(mask: np.ndarray, clip: float) -> np.ndarray:
    inside = distance_transform_edt(mask)
    outside = distance_transform_edt(~mask)
    return np.clip(inside - outside, -clip, clip).astype(np.float32)


def validate_manifest(manifest: pd.DataFrame, base: Path) -> pd.DataFrame:
    required = {"volume_id", "split", "raw_path", "prediction_path", "z_start", "z_end"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    manifest = manifest.copy().reset_index(drop=True)
    manifest["volume_id"] = manifest["volume_id"].map(safe_id)
    manifest["split"] = manifest["split"].astype(str).str.strip()
    bad_splits = sorted(set(manifest["split"]) - {"train", "val", "test"})
    if bad_splits:
        raise ValueError(f"Unexpected manifest split values: {bad_splits}")
    manifest["z_start"] = manifest["z_start"].astype(int)
    manifest["z_end"] = manifest["z_end"].astype(int)
    if (manifest["z_end"] < manifest["z_start"]).any():
        raise ValueError("Manifest contains z_end < z_start")
    manifest["raw_path"] = manifest["raw_path"].map(
        lambda v: str(resolve_manifest_path(v, base))
    )
    manifest["prediction_path"] = manifest["prediction_path"].map(
        lambda v: str(resolve_manifest_path(v, base))
    )
    if "gt_path" not in manifest:
        manifest["gt_path"] = ""
    manifest["gt_path"] = manifest["gt_path"].map(
        lambda v: ""
        if resolve_manifest_path(v, base) is None
        else str(resolve_manifest_path(v, base))
    )
    volume_roles = manifest.groupby("volume_id")["split"].agg(lambda s: set(s))
    bad = {
        volume: sorted(roles)
        for (volume, roles) in volume_roles.items()
        if "test" in roles and len(roles) > 1
    }
    if bad:
        raise ValueError(f"A test volume also appears in train/val: {bad}")
    for (volume_id, group) in manifest.groupby("volume_id"):
        records = list(group.itertuples(index=False))
        for (i, left) in enumerate(records):
            for right in records[i + 1 :]:
                if max(int(left.z_start), int(right.z_start)) <= min(
                    int(left.z_end), int(right.z_end)
                ):
                    raise ValueError(
                        f"Overlapping z ranges for {volume_id}: {left.split}[{left.z_start},{left.z_end}] vs {right.split}[{right.z_start},{right.z_end}]"
                    )
    return manifest


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    building = out_dir.with_name(out_dir.name + ".building")
    if out_dir.exists() or building.exists():
        raise FileExistsError(f"Refusing to overwrite: {out_dir} or {building}")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if not 0 <= args.min_valid_fraction <= 1:
        raise ValueError("--min-valid-fraction must be in [0,1]")
    class_ids = parse_int_list(args.class_ids)
    if not class_ids or not set(class_ids) <= {1, 2, 3}:
        raise ValueError(f"Invalid class ids: {class_ids}")
    samples_per_split = parse_int_map(args.samples_per_split)
    if set(samples_per_split) != {"train", "val", "test"}:
        raise ValueError("--samples-per-split must define train, val and test")
    min_ratios = parse_float_map(args.min_ratios)
    patch_shape = parse_shape(args.patch_shape)
    sampling_envelope_shape = (
        patch_shape
        if not args.sampling_envelope_shape.strip()
        else parse_shape(args.sampling_envelope_shape)
    )
    if any(
        (
            envelope < patch
            for (envelope, patch) in zip(sampling_envelope_shape, patch_shape)
        )
    ):
        raise ValueError(
            f"--sampling-envelope-shape must be at least as large as --patch-shape axis by axis: envelope={sampling_envelope_shape}, patch={patch_shape}"
        )
    prediction_valid_border = parse_nonnegative_triplet(
        args.prediction_valid_border, "--prediction-valid-border"
    )
    grid_stride = parse_shape(args.grid_stride)
    half = tuple((v // 2 for v in patch_shape))
    sampling_half = tuple((v // 2 for v in sampling_envelope_shape))
    source_manifest = pd.read_csv(manifest_path)
    source_manifest["gt_path"] = ""
    manifest = validate_manifest(source_manifest, manifest_path.parent)
    for path_text in (
        manifest["raw_path"].tolist() + manifest["prediction_path"].tolist()
    ):
        if not Path(path_text).is_file():
            raise FileNotFoundError(path_text)
    for path_text in manifest["gt_path"].astype(str):
        if path_text and (not Path(path_text).is_file()):
            raise FileNotFoundError(path_text)
    quota: dict[tuple[str, str, int], int] = {}
    volume_quota_summary: dict[str, dict[str, int]] = {}
    for (split, total) in samples_per_split.items():
        volume_ids = (
            manifest.loc[manifest["split"].eq(split), "volume_id"]
            .drop_duplicates()
            .tolist()
        )
        allocation = allocate_exact(total, list(range(len(volume_ids))))
        for cid in class_ids:
            for (position, volume_id) in enumerate(volume_ids):
                count = allocation[position]
                quota[str(volume_id), split, cid] = count
                volume_quota_summary.setdefault(f"{split}:class{cid}", {})[
                    str(volume_id)
                ] = count
    building.mkdir(parents=True)
    raw_dir = building / "raw_3d_crops"
    mask_dir = building / "mask_3d_crops"
    sdf_dir = building / "local_sdf_3d_crops"
    raw_dir.mkdir()
    mask_dir.mkdir()
    sdf_dir.mkdir()
    final_raw_dir = out_dir / raw_dir.name
    final_mask_dir = out_dir / mask_dir.name
    final_sdf_dir = out_dir / sdf_dir.name
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    segment_log: dict[str, Any] = {}
    volume_prediction_audit: dict[str, Any] = {}
    for (volume_id, group) in manifest.groupby("volume_id", sort=False):
        first = group.iloc[0]
        raw_path = Path(first["raw_path"])
        prediction_path = Path(first["prediction_path"])
        gt_path = Path(first["gt_path"]) if str(first["gt_path"]) else None
        if (
            group["raw_path"].nunique() != 1
            or group["prediction_path"].nunique() != 1
            or group["gt_path"].nunique() != 1
        ):
            raise ValueError(
                f"Volume {volume_id} has inconsistent file paths across manifest rows"
            )
        print(f"loading {volume_id} raw: {raw_path}", flush=True)
        raw = tifffile.imread(raw_path)
        print(f"loading {volume_id} prediction: {prediction_path}", flush=True)
        prediction = tifffile.imread(prediction_path)
        if raw.ndim != 3 or prediction.ndim != 3 or raw.shape != prediction.shape:
            raise ValueError(
                f"Volume mismatch for {volume_id}: raw={raw.shape}, pred={prediction.shape}"
            )
        if any(
            (
                2 * border >= size
                for (border, size) in zip(prediction_valid_border, prediction.shape)
            )
        ):
            raise ValueError(
                f"Prediction-valid border removes an entire axis for {volume_id}: border={prediction_valid_border}, shape={prediction.shape}"
            )
        if any(
            (
                2 * (border + sample_half) > size
                for (border, sample_half, size) in zip(
                    prediction_valid_border, sampling_half, prediction.shape
                )
            )
        ):
            raise ValueError(
                f"Sampling envelope cannot fit inside the valid prediction region for {volume_id}: border={prediction_valid_border}, envelope={sampling_envelope_shape}, shape={prediction.shape}"
            )
        prediction_values = {int(v) for v in np.unique(prediction)}
        if not prediction_values <= VALID_PREDICTION_LABELS:
            raise ValueError(
                f"Unexpected prediction labels for {volume_id}: {prediction_values}"
            )
        valid_slices = tuple(
            (
                slice(border, size - border if border else size)
                for (border, size) in zip(prediction_valid_border, prediction.shape)
            )
        )
        missing_inside_valid_region = int(
            np.count_nonzero(prediction[valid_slices] == -1)
        )
        valid_region_voxels = int(
            np.prod([item.stop - item.start for item in valid_slices])
        )
        volume_prediction_audit[str(volume_id)] = {
            "nominal_valid_region_voxels": valid_region_voxels,
            "unknown_voxels_in_nominal_valid_region": missing_inside_valid_region,
            "unknown_fraction_in_nominal_valid_region": float(
                missing_inside_valid_region / valid_region_voxels
            ),
        }
        gt = None
        for (split, split_segments) in group.groupby("split", sort=False):
            split = str(split)
            segment_ranges: dict[int, tuple[int, int]] = {}
            for (row_index, segment) in split_segments.iterrows():
                (z_start, z_end) = (int(segment["z_start"]), int(segment["z_end"]))
                if z_start < 0 or z_end >= prediction.shape[0]:
                    raise ValueError(
                        f"z range outside {volume_id}: [{z_start},{z_end}] vs {prediction.shape}"
                    )
                segment_ranges[int(row_index)] = (z_start, z_end)
            for cid in class_ids:
                target_count = quota[str(volume_id), split, cid]
                candidate_parts: list[np.ndarray] = []
                for (row_index, (z_start, z_end)) in segment_ranges.items():
                    local = np.argwhere(prediction[z_start : z_end + 1] == cid)
                    if not len(local):
                        continue
                    local[:, 0] += z_start
                    inside_segment = (
                        (
                            local[:, 0] - sampling_half[0]
                            >= max(z_start, prediction_valid_border[0])
                        )
                        & (
                            local[:, 0] + sampling_half[0]
                            <= min(
                                z_end + 1,
                                prediction.shape[0] - prediction_valid_border[0],
                            )
                        )
                        & (local[:, 1] - sampling_half[1] >= prediction_valid_border[1])
                        & (
                            local[:, 1] + sampling_half[1]
                            <= prediction.shape[1] - prediction_valid_border[1]
                        )
                        & (local[:, 2] - sampling_half[2] >= prediction_valid_border[2])
                        & (
                            local[:, 2] + sampling_half[2]
                            <= prediction.shape[2] - prediction_valid_border[2]
                        )
                    )
                    local = local[inside_segment]
                    if len(local):
                        candidate_parts.append(
                            np.column_stack(
                                [
                                    local,
                                    np.full(len(local), int(row_index), dtype=np.int64),
                                ]
                            )
                        )
                candidates = (
                    np.concatenate(candidate_parts, axis=0)
                    if candidate_parts
                    else np.empty((0, 4), dtype=np.int64)
                )
                chosen: list[
                    tuple[int, int, int, float, float, float, int, int, int]
                ] = []
                seen: set[tuple[int, int, int]] = set()
                tries = 0
                rejected_low_coverage = 0
                rejected_low_ratio = 0
                max_tries = max(1, target_count * args.max_tries_factor)
                while (
                    len(chosen) < target_count and tries < max_tries and len(candidates)
                ):
                    tries += 1
                    (z, y, x, row_index) = map(
                        int, candidates[rng.integers(0, len(candidates))]
                    )
                    key = (
                        z // grid_stride[0],
                        y // grid_stride[1],
                        x // grid_stride[2],
                    )
                    if key in seen:
                        continue
                    slices = (
                        slice(z - half[0], z + half[0]),
                        slice(y - half[1], y + half[1]),
                        slice(x - half[2], x + half[2]),
                    )
                    prediction_crop = prediction[slices]
                    known_voxels = int(np.count_nonzero(prediction_crop != -1))
                    valid_fraction = float(known_voxels / prediction_crop.size)
                    if valid_fraction < args.min_valid_fraction:
                        rejected_low_coverage += 1
                        continue
                    source_mask = prediction_crop == cid
                    ratio_all = float(source_mask.mean())
                    if ratio_all < min_ratios.get(cid, 0.0):
                        rejected_low_ratio += 1
                        continue
                    ratio_valid = float(np.count_nonzero(source_mask) / known_voxels)
                    (z_start, z_end) = segment_ranges[row_index]
                    seen.add(key)
                    chosen.append(
                        (
                            z,
                            y,
                            x,
                            ratio_all,
                            ratio_valid,
                            valid_fraction,
                            int(prediction_crop.size - known_voxels),
                            z_start,
                            z_end,
                        )
                    )
                log_key = f"{volume_id}:{split}:class{cid}"
                segment_log[log_key] = {
                    "candidate_coords_across_segments": int(len(candidates)),
                    "requested": target_count,
                    "chosen": len(chosen),
                    "tries": tries,
                    "rejected_low_coverage": rejected_low_coverage,
                    "rejected_low_target_ratio_all_voxels": rejected_low_ratio,
                    "z_ranges": [list(values) for values in segment_ranges.values()],
                }
                print(log_key, segment_log[log_key], flush=True)
                if len(chosen) != target_count:
                    raise RuntimeError(
                        f"Could not fill quota for {log_key}: {len(chosen)}/{target_count}. Adjust manifest ranges or sampling settings; no thresholds were changed automatically."
                    )
                for (
                    z,
                    y,
                    x,
                    ratio_all,
                    ratio_valid,
                    valid_fraction,
                    unknown_voxels,
                    z_start,
                    z_end,
                ) in chosen:
                    index_within_group = sum(
                        (
                            1
                            for existing in rows
                            if existing["volume_id"] == volume_id
                            and existing["split"] == split
                            and (existing["source_class_id"] == cid)
                        )
                    )
                    stage2_id = (
                        f"{volume_id}_class{cid}_{split}_{index_within_group:04d}"
                    )
                    slices = (
                        slice(z - half[0], z + half[0]),
                        slice(y - half[1], y + half[1]),
                        slice(x - half[2], x + half[2]),
                    )
                    raw_crop = raw[slices]
                    prediction_crop = prediction[slices]
                    mask_crop = prediction_crop == cid
                    sdf_crop = mask_to_sdf(mask_crop, args.sdf_clip)
                    raw_name = f"{stage2_id}_raw.tif"
                    mask_name = f"{stage2_id}_mask.tif"
                    sdf_name = f"{stage2_id}_local_sdf.tif"
                    tifffile.imwrite(raw_dir / raw_name, raw_crop)
                    tifffile.imwrite(mask_dir / mask_name, mask_crop.astype(np.uint8))
                    tifffile.imwrite(sdf_dir / sdf_name, sdf_crop)
                    record: dict[str, Any] = {
                        "stage2_id": stage2_id,
                        "volume_id": volume_id,
                        "split": split,
                        "source_class_id": cid,
                        "target_ratio": ratio_all,
                        "target_ratio_valid": ratio_valid,
                        "target_ratio_all_voxels": ratio_all,
                        "voxel_count": int(mask_crop.sum()),
                        "center_z": z,
                        "center_y": y,
                        "center_x": x,
                        "crop_depth": patch_shape[0],
                        "crop_height": patch_shape[1],
                        "crop_width": patch_shape[2],
                        "segment_z_start": z_start,
                        "segment_z_end": z_end,
                        "prediction_valid_border_z": prediction_valid_border[0],
                        "prediction_valid_border_y": prediction_valid_border[1],
                        "prediction_valid_border_x": prediction_valid_border[2],
                        "sampling_envelope_depth": sampling_envelope_shape[0],
                        "sampling_envelope_height": sampling_envelope_shape[1],
                        "sampling_envelope_width": sampling_envelope_shape[2],
                        "prediction_unknown_voxels": unknown_voxels,
                        "prediction_valid_voxels": int(
                            prediction_crop.size - unknown_voxels
                        ),
                        "prediction_valid_fraction": valid_fraction,
                        "raw_3d_path": str(final_raw_dir / raw_name),
                        "mask_3d_path": str(final_mask_dir / mask_name),
                        "local_sdf_3d_path": str(final_sdf_dir / sdf_name),
                        "raw_volume_path": str(raw_path),
                        "prediction_volume_path": str(prediction_path),
                        "gt_volume_path": "" if gt_path is None else str(gt_path),
                    }
                    rows.append(record)
        del raw, prediction, gt
    crops = pd.DataFrame(rows)
    expected = {
        (split, cid): count
        for (split, count) in samples_per_split.items()
        for cid in class_ids
    }
    actual = crops.groupby(["split", "source_class_id"]).size().to_dict()
    if actual != expected:
        raise AssertionError(
            f"Final count mismatch: actual={actual}, expected={expected}"
        )
    summary = {
        "passed": True,
        "manifest": str(manifest_path),
        "out_dir": str(out_dir),
        "class_ids": class_ids,
        "samples_per_split": samples_per_split,
        "patch_shape": list(patch_shape),
        "sampling_envelope_shape": list(sampling_envelope_shape),
        "prediction_valid_border": list(prediction_valid_border),
        "min_ratios": min_ratios,
        "min_valid_fraction": args.min_valid_fraction,
        "missing_prediction_policy": "-1 is recorded as unknown coverage and is false in the source-class mask; canonical target ratio uses all crop voxels; no coverage rejection when min_valid_fraction=0",
        "volume_quota_by_split_class": volume_quota_summary,
        "grid_stride": list(grid_stride),
        "sdf_clip": args.sdf_clip,
        "seed": args.seed,
        "manifest_rows": manifest.to_dict(orient="records"),
        "volume_prediction_audit": volume_prediction_audit,
        "segment_log": segment_log,
    }
    crops.to_csv(building / args.output_csv, index=False)
    (building / "stage2_class123_multivolume_pool_build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    building.rename(out_dir)
    print("saved:", out_dir / args.output_csv)
    print("saved:", out_dir / "stage2_class123_multivolume_pool_build_summary.json")
    print(pd.crosstab(crops["source_class_id"], crops["split"]))
    print("MULTI-VOLUME STAGE-II POOL BUILD PASSED")


if __name__ == "__main__":
    main()
