"""Build model inputs separately from supervised quality targets."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile
from .geometry import crop_slices, mask_to_sdf, local_binary_metrics, semantic_metrics
from .io import volume_spec, fresh_output, read_json, write_json

IDENTITY = ["stage2_id", "volume_id", "split", "source_class_id"]
CENTERS = IDENTITY + ["center_z", "center_y", "center_x"]


def open_volume(path):
    try:
        return tifffile.memmap(path)
    except ValueError:
        return tifffile.imread(path)


def validate_centers(frame, cfg, split):
    if set(CENTERS) - set(frame) or frame.empty or frame.stage2_id.duplicated().any():
        raise ValueError("Invalid, empty, or duplicate region identities")
    if (
        not frame.stage2_id.astype(str)
        .map(lambda s: bool(re.fullmatch("[A-Za-z0-9_-]+", s)))
        .all()
    ):
        raise ValueError(
            "Region IDs must be safe filenames using letters, digits, underscore or dash"
        )
    if not set(frame.source_class_id.astype(int)) <= {1, 2, 3}:
        raise ValueError("Source class IDs must be 1, 2 or 3")
    allowed = (
        set(cfg["development_volume_ids"])
        if split == "development"
        else {cfg["test_volume_id"]}
    )
    if not set(frame.volume_id.astype(str)) <= allowed:
        raise ValueError("Region volume IDs disagree with the requested split")
    valid_splits = {"train", "val"} if split == "development" else {"test"}
    if not set(frame.split) <= valid_splits:
        raise ValueError("Training/test split leakage in center table")


def prepare(cfg, spec_path, centers_path, split, out_dir):
    if centers_path is None:
        raise ValueError("Provide centers from sample using --centers")
    source = Path(centers_path)
    frame = pd.read_csv(source)
    frame = (
        frame[
            frame.split.isin(["train", "val"] if split == "development" else ["test"])
        ][CENTERS]
        .copy()
        .reset_index(drop=True)
    )
    validate_centers(frame, cfg, split)
    spec = volume_spec(spec_path).set_index("volume_id")
    shape = tuple(cfg["input_shape"])
    with fresh_output(out_dir) as (work, final):
        (work / "raw").mkdir()
        (work / "local_sdf").mkdir()
        for (vid, group) in frame.groupby("volume_id", sort=False):
            row = spec.loc[vid]
            raw = open_volume(row.raw_path)
            pred = open_volume(row.prediction_path)
            if raw.ndim != 3 or raw.shape != pred.shape:
                raise ValueError(f"Raw/prediction geometry mismatch: {vid}")
            valid_labels = (
                {-1, 0, 1, 2, 3} if cfg["profile"] == "betaseg" else {0, 1, 2, 3}
            )
            if not set(np.unique(pred)) <= valid_labels:
                raise ValueError(f"Unexpected prediction labels: {vid}")
            for (index, r) in group.iterrows():
                center = tuple((int(r["center_" + a]) for a in "zyx"))
                slices = crop_slices(center, shape)
                if any(
                    (s.start < 0 or s.stop > n for (s, n) in zip(slices, pred.shape))
                ):
                    raise ValueError(f"Out-of-bounds region: {r.stage2_id}")
                if int(pred[center]) != int(r.source_class_id):
                    raise ValueError(
                        f"Center does not belong to source class: {r.stage2_id}; resample changed predictions"
                    )
                raw_crop = np.asarray(raw[slices])
                mask = np.asarray(pred[slices]) == int(r.source_class_id)
                raw_file = Path("raw") / (r.stage2_id + "_raw.tif")
                sdf_file = Path("local_sdf") / (r.stage2_id + "_local_sdf.tif")
                tifffile.imwrite(work / raw_file, raw_crop)
                tifffile.imwrite(work / sdf_file, mask_to_sdf(mask, cfg["sdf_clip"]))
                frame.loc[index, "raw_3d_path"] = str(final / raw_file)
                frame.loc[index, "local_sdf_3d_path"] = str(final / sdf_file)
            del raw, pred
        frame.to_csv(work / "regions.csv", index=False)
        write_json(
            work / "pool.json",
            dict(
                passed=True, config=cfg, split=split, regions=len(frame), gt_read=False
            ),
        )
    return final


def load_pool(pool):
    pool = Path(pool).resolve()
    summary = read_json(pool / "pool.json")
    if not summary.get("passed") or summary.get("gt_read") is not False:
        raise ValueError("Input pool must be built without GT")
    frame = pd.read_csv(pool / "regions.csv")
    validate_centers(frame, summary["config"], summary["split"])
    return (frame, summary)


def targets(pool, spec_path, out_dir):
    pool = Path(pool).resolve()
    (frame, summary) = load_pool(pool)
    cfg = summary["config"]
    is_test = summary["split"] == "test"
    spec = volume_spec(spec_path).set_index("volume_id")
    shape = tuple(cfg["input_shape"])
    core = tuple(cfg["core_shape"])
    offsets = [(a - b) // 2 for (a, b) in zip(shape, core)]
    core_slice = tuple((slice(o, o + n) for (o, n) in zip(offsets, core)))
    result = frame.copy()
    for (vid, group) in frame.groupby("volume_id", sort=False):
        row = spec.loc[vid]
        pred = open_volume(row.prediction_path)
        gt = open_volume(row.gt_path)
        if pred.shape != gt.shape:
            raise ValueError("Prediction/GT shape mismatch")
        for (index, r) in group.iterrows():
            slices = crop_slices(tuple((int(r["center_" + a]) for a in "zyx")), shape)
            p = np.asarray(pred[slices])
            g = np.asarray(gt[slices])
            cid = int(r.source_class_id)
            if cfg["profile"] == "urocell":
                if not set(np.unique(g)) <= {0, 1, 2, 3}:
                    raise ValueError("UroCell GT must be fully labeled")
                m = semantic_metrics(p[core_slice], g[core_slice], cid)
                full = semantic_metrics(p, g, cid)
                valid = True
            else:
                m = local_binary_metrics(
                    p[core_slice], g[core_slice], cid, cfg["minimum_known_gt_fraction"]
                )
                full = local_binary_metrics(p, g, cid, cfg["minimum_known_gt_fraction"])
                valid = m["quality_target_evaluable"]
            result.loc[index, "quality_target"] = m["semantic_dice"]
            result.loc[index, "full_region_quality"] = full["semantic_dice"]
            result.loc[index, "quality_target_evaluable"] = bool(valid)
        del pred, gt
    if not is_test:
        result = result.sort_values(
            ["split", "source_class_id", "volume_id", "stage2_id"]
        ).reset_index(drop=True)
    valid = result.quality_target_evaluable.astype(bool)
    with fresh_output(out_dir) as (work, final):
        result.to_csv(work / "targets_all.csv", index=False)
        result.loc[valid].to_csv(work / "dataset.csv", index=False)
        write_json(
            work / "dataset.json",
            dict(
                passed=True,
                config=cfg,
                teacher_student_used=False,
                c4_rows_used=int(len(result)) if is_test else 0,
                test_rows_used=int(len(result)) if is_test else 0,
                rows=len(result),
                evaluable_rows=int(valid.sum()),
            ),
        )
    return final
