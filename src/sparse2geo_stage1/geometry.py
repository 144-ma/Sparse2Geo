"""Surface-distance metrics; class2_ result keys are retained for compatibility."""
import numpy as np
from scipy import ndimage as ndi

def target_bbox(gt_mask, pred_mask, padding=2):
    union = gt_mask | pred_mask
    indices = np.nonzero(union)

    if len(indices[0]) == 0:
        raise RuntimeError("Target class is empty in both masks")

    slices = []

    for axis, coords in enumerate(indices):
        start = max(0, int(coords.min()) - padding)
        stop = min(union.shape[axis], int(coords.max()) + padding + 1)
        slices.append(slice(start, stop))

    del union, indices
    return tuple(slices)

def surface_metrics(
    gt,
    pred,
    valid,
    class_id,
    spacing,
    tolerances,
):
    gt_mask = (gt == class_id) & valid
    pred_mask = (pred == class_id) & valid

    crop = target_bbox(gt_mask, pred_mask)

    gt_mask = gt_mask[crop]
    pred_mask = pred_mask[crop]
    valid_crop = valid[crop]

    structure = ndi.generate_binary_structure(3, 1)

    # Ignore surfaces created next to GT-ignore regions. Outside the physical
    # Z volume is retained, while excluded XY/invalid GT regions are ignored.
    valid_core = ndi.binary_erosion(
        valid_crop,
        structure=structure,
        border_value=1,
    )

    gt_eroded = ndi.binary_erosion(
        gt_mask,
        structure=structure,
        border_value=0,
    )
    pred_eroded = ndi.binary_erosion(
        pred_mask,
        structure=structure,
        border_value=0,
    )

    gt_surface = gt_mask & ~gt_eroded & valid_core
    pred_surface = pred_mask & ~pred_eroded & valid_core

    gt_surface_count = int(gt_surface.sum())
    pred_surface_count = int(pred_surface.sum())

    if gt_surface_count == 0 or pred_surface_count == 0:
        raise RuntimeError(
            f"Empty surface: gt={gt_surface_count}, "
            f"pred={pred_surface_count}"
        )

    distance_to_pred = ndi.distance_transform_edt(
        ~pred_surface,
        sampling=spacing,
    )
    gt_to_pred = distance_to_pred[gt_surface].astype(
        np.float64,
        copy=True,
    )
    del distance_to_pred

    distance_to_gt = ndi.distance_transform_edt(
        ~gt_surface,
        sampling=spacing,
    )
    pred_to_gt = distance_to_gt[pred_surface].astype(
        np.float64,
        copy=True,
    )
    del distance_to_gt

    assd = (
        float(gt_to_pred.sum()) + float(pred_to_gt.sum())
    ) / (gt_to_pred.size + pred_to_gt.size)

    hd95 = max(
        float(np.percentile(gt_to_pred, 95)),
        float(np.percentile(pred_to_gt, 95)),
    )

    result = {
        "class2_assd": assd,
        "class2_hd95": hd95,
        "class2_gt_surface_voxels": gt_surface_count,
        "class2_pred_surface_voxels": pred_surface_count,
    }

    for tolerance in tolerances:
        numerator = (
            int(np.count_nonzero(gt_to_pred <= tolerance))
            + int(np.count_nonzero(pred_to_gt <= tolerance))
        )
        denominator = gt_to_pred.size + pred_to_gt.size

        key = f"class2_surface_dice_t{tolerance:g}"
        result[key] = numerator / denominator

    return result
