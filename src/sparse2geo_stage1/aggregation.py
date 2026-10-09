#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Fixed three-view geometric teacher recipe used by the final experiments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile as tiff
from skimage import measure, morphology


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usegment-root", help="Optional backend checkout; otherwise use installed segment3D")
    parser.add_argument("--pred", required=True, help="Semantic prediction TIFF path")
    parser.add_argument("--output-dir", required=True, help="output directory")
    parser.add_argument("--class-id", type=int, default=2, help="Teacher foreground class")
    parser.add_argument("--image", default="", help="Optional raw image for visualization")
    return parser.parse_args()


def ensure_import(usegment_root: Path) -> None:
    usegment_root = usegment_root.resolve()
    if str(usegment_root) not in sys.path:
        sys.path.insert(0, str(usegment_root))


def label_each_slice(binary_stack: np.ndarray, min_slice_size: int) -> np.ndarray:
    out = np.zeros(binary_stack.shape, dtype=np.uint16)
    for idx in range(binary_stack.shape[0]):
        lab = measure.label(binary_stack[idx].astype(bool), connectivity=2)
        if min_slice_size > 0 and lab.max() > 0:
            kept = morphology.remove_small_objects(lab, min_size=min_slice_size)
            lab = measure.label(kept > 0, connectivity=2)
        out[idx] = lab.astype(np.uint16)
    return out


def save_mid_slice_viz(
    out_png: Path,
    z: int,
    image: np.ndarray | None,
    pred_bin: np.ndarray,
    agg_bin: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    ncols = 3 if image is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
    col = 0

    if image is not None:
        axes[col].imshow(image[z], cmap="gray")
        axes[col].set_title(f"Source z={z}")
        axes[col].axis("off")
        col += 1

    axes[col].imshow(pred_bin[z], cmap="gray")
    axes[col].set_title("Pred Binary")
    axes[col].axis("off")
    col += 1

    axes[col].imshow(agg_bin[z], cmap="gray")
    axes[col].set_title("u-Segment3D Binary")
    axes[col].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=True)

    if args.usegment_root:
        ensure_import(Path(args.usegment_root))
    import segment3D.parameters as uparams
    import segment3D.usegment3d as usegment3d
    import segment3D.filters as ufilters

    pred = tiff.imread(args.pred)
    if pred.ndim != 3 or args.class_id < 0:
        raise ValueError("Expected a ZYX prediction and a nonnegative class id")
    pred_bin = pred == args.class_id

    labels_xy = label_each_slice(pred_bin, 8)
    labels_xz = label_each_slice(pred_bin.transpose(1, 0, 2), 8)
    labels_yz = label_each_slice(pred_bin.transpose(2, 0, 1), 8)
    for view, labels in (("xy", labels_xy), ("xz", labels_xz), ("yz", labels_yz)):
        tiff.imwrite(out_dir / f"labels_{view}.tif", labels.astype(np.uint16))

    params = uparams.get_2D_to_3D_aggregation_params()
    params["indirect_method"]["dtform_method"] = "cellpose_skel"
    params["indirect_method"]["smooth_skel_sigma"] = 1.0
    params["gradient_descent"]["gradient_decay"] = 0.25
    params["gradient_descent"]["n_iter"] = 250
    params["gradient_descent"]["momenta"] = 0.98
    params["gradient_descent"]["debug_viz"] = False
    params["postprocess_binary"]["remove_small_objects"] = 64
    params["postprocess_binary"]["binary_fill_holes"] = True

    seg3d, (prob3d, grad3d) = usegment3d.aggregate_2D_to_3D_segmentation_indirect_method(
        segmentations=[labels_xy, labels_xz, labels_yz],
        img_xy_shape=pred.shape,
        precomputed_binary=None,
        params=params,
        savefolder=str(out_dir),
        basename="eps_usegment3d",
    )

    seg3d = ufilters.remove_small_labels(seg3d, min_size=64)

    agg_bin = seg3d > 0
    tiff.imwrite(out_dir / "aggregated_labels.tif", seg3d.astype(np.uint16))
    tiff.imwrite(out_dir / "aggregated_binary.tif", agg_bin.astype(np.uint8))
    tiff.imwrite(out_dir / "pred_binary.tif", pred_bin.astype(np.uint8))
    tiff.imwrite(out_dir / "combined_prob3d.tif", np.asarray(prob3d, dtype=np.float32))

    summary: dict[str, object] = {
        "pred_path": str(Path(args.pred).resolve()),
        "target": "class",
        "class_id": args.class_id,
        "views": ["xy", "xz", "yz"],
        "pred_binary_voxels": int(pred_bin.sum()),
        "agg_binary_voxels": int(agg_bin.sum()),
        "params": {
            "dtform_method": "cellpose_skel",
            "smooth_skel_sigma": 1.0,
            "gradient_decay": 0.25,
            "n_iter": 250,
            "momenta": 0.98,
            "min_slice_size": 8,
            "remove_small_3d": 64,
        },
    }

    if args.image:
        image = tiff.imread(args.image)
    else:
        image = None

    z = pred.shape[0] // 2
    save_mid_slice_viz(out_dir / f"compare_z{z}.png", z, image, pred_bin, agg_bin)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
