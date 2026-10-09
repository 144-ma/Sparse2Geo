from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile as tiff
from scipy import ndimage as ndi


KEY_TO_RAW_DIR_CANDIDATES = {
    "high_c1": ["high_c1", "hc1"],
    "high_c2": ["high_c2", "hc2"],
    "high_c3": ["high_c3", "hc3"],
    "high_c4": ["high_c4", "hc4"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild BetaSeg semantic labels from raw organelle masks."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Root directory containing hc1/hc2/hc3/hc4 raw folders.",
    )
    parser.add_argument(
        "--out-clean",
        type=Path,
        required=True,
        help="Output root for data_clean.",
    )
    parser.add_argument(
        "--out-exclusive",
        type=Path,
        required=True,
        help="Output root for data_clean_exclusivev1.",
    )
    parser.add_argument(
        "--keys",
        type=str,
        default="high_c1,high_c2,high_c3,high_c4",
        help="Comma-separated keys to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs if present.",
    )
    parser.add_argument(
        "--outside-label",
        type=int,
        choices=[-1],
        default=-1,
        help=(
            "Label value used outside the membrane_full_mask when rebuilding *_gt.tif. "
            "The final reconstruction uses -1 (ignored)."
        ),
    )
    parser.add_argument(
        "--exclusive-fill-mode",
        choices=["volume"],
        default="volume",
        help=(
            "The final reconstruction applies 3D binary_fill_holes to the full volume."
        ),
    )
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_tiff(path: Path, arr: np.ndarray, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use --overwrite to replace it.")
    ensure_parent(path)
    tiff.imwrite(path, arr)


def load_mask(path: Path) -> np.ndarray:
    arr = tiff.imread(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D TIFF at {path}, got shape {arr.shape}")
    return arr


def resolve_raw_dir(raw_root: Path, key: str) -> Path:
    for candidate in KEY_TO_RAW_DIR_CANDIDATES[key]:
        candidate_path = raw_root / candidate
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(
        f"{key} raw directory not found under {raw_root}. "
        f"Tried: {KEY_TO_RAW_DIR_CANDIDATES[key]}"
    )


def build_semantic_gt(
    membrane_full_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    granules_mask: np.ndarray,
    mitochondria_mask: np.ndarray,
    outside_label: int,
) -> np.ndarray:
    shapes = {
        membrane_full_mask.shape,
        nucleus_mask.shape,
        granules_mask.shape,
        mitochondria_mask.shape,
    }
    if len(shapes) != 1:
        raise ValueError(
            "Input masks must have identical shapes, got: "
            f"{membrane_full_mask.shape}, {nucleus_mask.shape}, "
            f"{granules_mask.shape}, {mitochondria_mask.shape}"
        )

    gt = np.full(membrane_full_mask.shape, fill_value=outside_label, dtype=np.int16)

    inside = membrane_full_mask > 0
    gt[inside] = 0

    # Raw semantic GT before exclusivity repair:
    # 1 nucleus, 2 granules, 3 mitochondria.
    gt[nucleus_mask > 0] = 1
    gt[granules_mask > 0] = 2
    gt[mitochondria_mask > 0] = 3
    return gt


def make_exclusive_v1(gt: np.ndarray, fill_mode: str) -> np.ndarray:
    gt_new = gt.copy()

    if fill_mode == "volume":
        c1 = gt == 1
        c1_filled = ndi.binary_fill_holes(c1)

        gt_new[gt_new == 1] = 0
        gt_new[gt_new == 2] = 0
        gt_new[gt_new == 3] = 0

        gt_new[c1_filled] = 1
        gt_new[(gt == 2) & (~c1_filled)] = 2
        gt_new[(gt == 3) & (~c1_filled)] = 3
        return gt_new.astype(np.int16, copy=False)

    raise ValueError(f"Final BetaSeg reconstruction requires volume filling, got: {fill_mode}")


def summarize_gt(name: str, gt: np.ndarray) -> str:
    vals, counts = np.unique(gt, return_counts=True)
    stats = ", ".join(f"{int(v)}:{int(c)}" for v, c in zip(vals, counts))
    return f"{name}: shape={gt.shape} dtype={gt.dtype} values={{ {stats} }}"


def process_key(
    raw_root: Path,
    out_clean_root: Path,
    out_exclusive_root: Path,
    key: str,
    overwrite: bool,
    fill_mode: str,
    outside_label: int,
) -> None:
    raw_dir = resolve_raw_dir(raw_root, key)
    source_path = raw_dir / f"{key}_source.tif"
    membrane_path = raw_dir / f"{key}_membrane_full_mask.tif"
    nucleus_path = raw_dir / f"{key}_nucleus_mask.tif"
    granules_path = raw_dir / f"{key}_granules.tif"
    mito_path = raw_dir / f"{key}_mitochondria_mask.tif"

    missing = [
        str(p)
        for p in [source_path, membrane_path, nucleus_path, granules_path, mito_path]
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(f"{key} missing required files: {missing}")

    source = load_mask(source_path)
    membrane = load_mask(membrane_path)
    nucleus = load_mask(nucleus_path)
    granules = load_mask(granules_path)
    mito = load_mask(mito_path)

    if len({source.shape, membrane.shape, nucleus.shape, granules.shape, mito.shape}) != 1:
        raise ValueError(
            f"{key} shape mismatch: "
            f"source={source.shape}, membrane={membrane.shape}, nucleus={nucleus.shape}, "
            f"granules={granules.shape}, mito={mito.shape}"
        )

    gt = build_semantic_gt(
        membrane,
        nucleus,
        granules,
        mito,
        outside_label=outside_label,
    )
    gt_exclusive = make_exclusive_v1(gt, fill_mode=fill_mode)

    clean_dir = out_clean_root / key
    exclusive_dir = out_exclusive_root / key

    save_tiff(clean_dir / f"{key}_source.tif", source.astype(source.dtype, copy=False), overwrite)
    save_tiff(clean_dir / f"{key}_membrane_full_mask.tif", membrane.astype(membrane.dtype, copy=False), overwrite)
    save_tiff(clean_dir / f"{key}_nucleus_mask.tif", nucleus.astype(nucleus.dtype, copy=False), overwrite)
    save_tiff(clean_dir / f"{key}_granules.tif", granules.astype(granules.dtype, copy=False), overwrite)
    save_tiff(clean_dir / f"{key}_mitochondria_mask.tif", mito.astype(mito.dtype, copy=False), overwrite)
    save_tiff(clean_dir / f"{key}_gt.tif", gt, overwrite)

    save_tiff(exclusive_dir / f"{key}_source.tif", source.astype(source.dtype, copy=False), overwrite)
    save_tiff(exclusive_dir / f"{key}_membrane_full_mask.tif", membrane.astype(membrane.dtype, copy=False), overwrite)
    save_tiff(exclusive_dir / f"{key}_nucleus_mask.tif", nucleus.astype(nucleus.dtype, copy=False), overwrite)
    save_tiff(exclusive_dir / f"{key}_granules.tif", granules.astype(granules.dtype, copy=False), overwrite)
    save_tiff(exclusive_dir / f"{key}_mitochondria_mask.tif", mito.astype(mito.dtype, copy=False), overwrite)
    save_tiff(exclusive_dir / f"{key}_gt.tif", gt_exclusive, overwrite)
    save_tiff(exclusive_dir / f"{key}_gt_exclusive_v1.tif", gt_exclusive, overwrite)

    print(f"[{key}]")
    print(f"  raw_dir: {raw_dir}")
    print(f"  {summarize_gt('gt', gt)}")
    print(f"  {summarize_gt('gt_exclusive_v1', gt_exclusive)}")
    print(f"  saved: {clean_dir / f'{key}_gt.tif'}")
    print(f"  saved: {exclusive_dir / f'{key}_gt.tif'}")
    print(f"  saved: {exclusive_dir / f'{key}_gt_exclusive_v1.tif'}")


def main() -> None:
    args = parse_args()
    keys = [x.strip() for x in args.keys.split(",") if x.strip()]

    for key in keys:
        if key not in KEY_TO_RAW_DIR_CANDIDATES:
            raise ValueError(f"Unsupported key: {key}")
        process_key(
            raw_root=args.raw_root,
            out_clean_root=args.out_clean,
            out_exclusive_root=args.out_exclusive,
            key=key,
            overwrite=args.overwrite,
            fill_mode=args.exclusive_fill_mode,
            outside_label=args.outside_label,
        )


if __name__ == "__main__":
    main()
