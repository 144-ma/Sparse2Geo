#!/usr/bin/env python3
"""Prepare the fixed UroCell background-plus-three-organelle task."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile


SPLITS = {
    "train": ("fib1-0-0-0", "fib1-3-3-0", "fib1-4-3-0"),
    "test": ("fib1-3-2-1",),
}

CLASSES = {
    0: {"name": "background_other", "source": "all unlabelled voxels"},
    1: {"name": "mitochondria", "source": "mito/binary"},
    2: {"name": "endolysosome", "source": "lyso/binary"},
    3: {"name": "fusiform_vesicle", "source": "fv/binary"},
}

# The source README reports approximately x=16 nm, y=16 nm, z=15 nm.
VOXEL_SIZE_ZYX_NM = (15.0, 16.0, 16.0)
EXPECTED_SHAPE_XYZ = (256, 256, 256)
XY_MARGIN = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="UroCell repository root containing data/, mito/, lyso/, and fv/",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_array(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    image = nib.load(str(path))
    array = np.asanyarray(image.dataobj)
    if array.shape != EXPECTED_SHAPE_XYZ:
        raise ValueError(f"{path}: expected {EXPECTED_SHAPE_XYZ}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: contains non-finite values")
    return image, array


def xyz_to_zyx(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array.transpose(2, 1, 0))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()

    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    statistics: list[dict] = []
    overlap_rows: list[dict] = []
    records: list[dict] = []

    for split, volumes in SPLITS.items():
        for volume in volumes:
            raw_path = source / "data" / f"{volume}.nii.gz"
            mask_paths = {
                1: source / "mito" / "binary" / f"{volume}.nii.gz",
                2: source / "lyso" / "binary" / f"{volume}.nii.gz",
                3: source / "fv" / "binary" / f"{volume}.nii.gz",
            }

            raw_nifti, raw_xyz = load_array(raw_path)
            if np.count_nonzero(raw_xyz != np.rint(raw_xyz)):
                raise ValueError(f"{raw_path}: intensities are not integer-valued")
            if float(raw_xyz.min()) < 0 or float(raw_xyz.max()) > 255:
                raise ValueError(f"{raw_path}: intensities do not fit uint8")
            raw_zyx = xyz_to_zyx(raw_xyz).astype(np.uint8, copy=False)

            masks_zyx: dict[int, np.ndarray] = {}
            source_headers = {}
            for class_id, path in mask_paths.items():
                label_nifti, label_xyz = load_array(path)
                unique = set(np.unique(label_xyz).astype(int).tolist())
                if not unique.issubset({0, 1}):
                    raise ValueError(f"{path}: expected binary values, got {sorted(unique)}")
                masks_zyx[class_id] = xyz_to_zyx(label_xyz != 0)
                source_headers[str(class_id)] = {
                    "dtype": str(label_xyz.dtype),
                    "zooms": [float(value) for value in label_nifti.header.get_zooms()[:3]],
                    "affine_matches_raw": bool(
                        np.allclose(label_nifti.affine, raw_nifti.affine)
                    ),
                }

            stacked = np.stack([masks_zyx[i] for i in (1, 2, 3)], axis=0)
            overlap_count = stacked.sum(axis=0)
            pair_counts = {
                "mitochondria_endolysosome": int(
                    np.count_nonzero(masks_zyx[1] & masks_zyx[2])
                ),
                "mitochondria_fusiform_vesicle": int(
                    np.count_nonzero(masks_zyx[1] & masks_zyx[3])
                ),
                "endolysosome_fusiform_vesicle": int(
                    np.count_nonzero(masks_zyx[2] & masks_zyx[3])
                ),
            }
            overlap_rows.append(
                {
                    "split": split,
                    "volume": volume,
                    **pair_counts,
                    "any_multiclass_overlap": int(np.count_nonzero(overlap_count > 1)),
                    "triple_overlap": int(np.count_nonzero(overlap_count == 3)),
                }
            )

            # Priority is rare-to-common: endolysosome > mitochondria > FV.
            # This resolves only a negligible number of boundary conflicts.
            label = np.zeros(raw_zyx.shape, dtype=np.uint8)
            label[masks_zyx[3]] = 3
            label[masks_zyx[1]] = 1
            label[masks_zyx[2]] = 2

            present = set(np.unique(label).astype(int).tolist())
            if present != {0, 1, 2, 3}:
                raise ValueError(f"{volume}: expected labels 0..3, got {sorted(present)}")

            image_path = output / split / "images" / f"{volume}.tif"
            label_path = output / split / "labels" / f"{volume}.tif"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(
                image_path,
                raw_zyx,
                compression="zlib",
                metadata={"axes": "ZYX"},
            )
            tifffile.imwrite(
                label_path,
                label,
                compression="zlib",
                metadata={"axes": "ZYX"},
            )

            saved_image = tifffile.imread(image_path)
            saved_label = tifffile.imread(label_path)
            if not np.array_equal(saved_image, raw_zyx):
                raise AssertionError(f"{volume}: saved image differs from converted source")
            if not np.array_equal(saved_label, label):
                raise AssertionError(f"{volume}: saved label differs from merged label")

            valid = np.zeros(label.shape, dtype=bool)
            valid[:, XY_MARGIN:-XY_MARGIN, XY_MARGIN:-XY_MARGIN] = True
            for region_name, region in (("whole", np.ones_like(valid)), ("xy_valid", valid)):
                counts = np.bincount(label[region].ravel(), minlength=4)
                total = int(region.sum())
                for class_id, count in enumerate(counts):
                    statistics.append(
                        {
                            "split": split,
                            "volume": volume,
                            "region": region_name,
                            "class_id": class_id,
                            "class_name": CLASSES[class_id]["name"],
                            "voxels": int(count),
                            "percent": 100.0 * int(count) / total,
                        }
                    )

            records.append(
                {
                    "split": split,
                    "volume": volume,
                    "source_shape_xyz": list(raw_xyz.shape),
                    "output_shape_zyx": list(raw_zyx.shape),
                    "source_dtype": str(raw_xyz.dtype),
                    "output_image_dtype": str(saved_image.dtype),
                    "output_label_dtype": str(saved_label.dtype),
                    "source_range": [float(raw_xyz.min()), float(raw_xyz.max())],
                    "output_range": [int(raw_zyx.min()), int(raw_zyx.max())],
                    "source_raw_sha256": sha256(raw_path),
                    "output_image_sha256": sha256(image_path),
                    "output_label_sha256": sha256(label_path),
                    "raw_header_zooms": [
                        float(value) for value in raw_nifti.header.get_zooms()[:3]
                    ],
                    "label_headers": source_headers,
                }
            )
            print(
                f"{split}/{volume}: XYZ {raw_xyz.shape} -> ZYX {raw_zyx.shape}, "
                f"image={saved_image.dtype}, labels={sorted(present)}, "
                f"overlaps={overlap_rows[-1]['any_multiclass_overlap']}"
            )

    mapping_rows = [
        {
            "class_id": class_id,
            "class_name": spec["name"],
            "source": spec["source"],
        }
        for class_id, spec in CLASSES.items()
    ]
    write_csv(output / "class_mapping.csv", mapping_rows)
    write_csv(output / "voxel_statistics.csv", statistics)
    write_csv(output / "overlap_statistics.csv", overlap_rows)
    write_json(
        output / "dataset.json",
        {
            "name": "urocell_selected_3class",
            "source": str(source),
            "source_array_order": "XYZ",
            "output_array_order": "ZYX",
            "voxel_size_zyx_nm": list(VOXEL_SIZE_ZYX_NM),
            "image_dtype": "uint8",
            "label_dtype": "uint8",
            "classes": {str(key): value for key, value in CLASSES.items()},
            "splits": {key: list(value) for key, value in SPLITS.items()},
            "patch_size": 64,
            "prediction_protocol": "complete Z; exclude 32 pixels at each XY edge",
            "overlap_policy": (
                "endolysosome overrides mitochondria; mitochondria overrides "
                "fusiform vesicle; all conflicts are recorded"
            ),
            "affine_policy": (
                "Source NIfTI affine/zoom metadata are inconsistent. Arrays are "
                "aligned by index and are not resampled from affine metadata."
            ),
        },
    )
    write_json(
        output / "conversion_manifest.json",
        {
            "source": str(source),
            "output": str(output),
            "conversion": (
                "NIfTI XYZ arrays transposed to TIFF ZYX; integer-valued float32 "
                "raw data cast losslessly to uint8"
            ),
            "records": records,
        },
    )

    print(f"Output: {output}")
    print("Source UroCell files were not modified.")


if __name__ == "__main__":
    main()
