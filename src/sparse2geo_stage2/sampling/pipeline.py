"""Dataset-specific sampling policies feeding the shared region interface."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import volume_spec, resource, argv, write_json, read_json, fresh_output
from ..data import CENTERS, open_volume


def sample_betaseg(cfg, spec_path, out_dir):
    from . import betaseg_pool

    spec = volume_spec(spec_path).set_index("volume_id")
    segments = pd.read_csv(resource("betaseg_segments.csv"))
    with fresh_output(out_dir) as (work, final):
        for col in ("raw_path", "prediction_path"):
            segments[col] = segments.volume_id.map(spec[col])
        segments["gt_path"] = ""
        if segments[["raw_path", "prediction_path"]].isna().any().any():
            raise ValueError("Missing BetaSeg volume IDs")
        segments.to_csv(work / "segments.csv", index=False)
        arguments = [
            "--manifest",
            work / "segments.csv",
            "--out-dir",
            work / "pool",
            "--class-ids",
            "1,2,3",
            "--samples-per-split",
            "train:1000,val:200,test:200",
            "--patch-shape",
            "32,96,96",
            "--sampling-envelope-shape",
            "96,96,96",
            "--prediction-valid-border",
            "0,32,32",
            "--min-ratios",
            "1:0.15,2:0.03,3:0.03",
            "--min-valid-fraction",
            "0",
            "--grid-stride",
            "8,24,24",
            "--sdf-clip",
            "16",
            "--seed",
            cfg["seed"],
        ]
        with argv(arguments):
            betaseg_pool.main()
        table = work / "pool/stage2_simple_class123_patch_crops.csv"
        rows = pd.read_csv(table)
        rows[CENTERS].to_csv(work / "centers.csv", index=False)
        for col in ("raw_3d_path", "mask_3d_path", "local_sdf_3d_path"):
            rows[col] = rows[col].map(lambda p: str(final / Path(p).relative_to(work)))
        rows.to_csv(table, index=False)
        write_json(
            work / "sampling.json",
            dict(passed=True, gt_read=False, profile="betaseg", seed=cfg["seed"]),
        )
    return final


def sample_urocell(cfg, spec_path, out_dir, split):
    from . import urocell_plan as plan
    from . import urocell_centers as centers

    spec = volume_spec(spec_path)
    with fresh_output(out_dir) as (work, final):
        spec.to_csv(work / "volumes.csv", index=False)
        if split == "development":
            dev = spec[spec.volume_id.isin(cfg["development_volume_ids"])]
            if list(dev.volume_id) != cfg["development_volume_ids"]:
                raise ValueError("Development volume order mismatch")
            for r in dev.itertuples():
                pred = open_volume(r.prediction_path)
                if pred.ndim != 3 or not set(np.unique(pred)) <= {0, 1, 2, 3}:
                    raise ValueError("Invalid UroCell prediction")
                del pred
            arguments = [
                "--volume-spec",
                work / "volumes.csv",
                "--out-dir",
                work / "spatial_plan",
                "--input-shape",
                "16,48,48",
                "--grid-stride",
                "4,12,12",
                "--min-ratios",
                "1:0.15,2:0.03,3:0.03",
                "--validation-depth",
                "64",
                "--guard-depth",
                "16",
                "--validation-start-step",
                "8",
                "--train-total-per-class",
                "1000",
                "--val-total-per-class",
                "200",
                "--train-to-val-ratio",
                "5",
                "--quota-step",
                "10",
                "--minimum-val-total-per-class",
                "50",
            ]
            with argv(arguments):
                plan.main()
            spatial = work / "spatial_plan"
            atlas = pd.read_csv(spatial / "prediction_only_candidate_atlas.csv")
            segments = pd.read_csv(spatial / "selected_spatial_plan.csv")
            summary = read_json(spatial / "spatial_plan_selection_summary.json")
            result = centers.select_centers(
                atlas, segments, summary, tuple(cfg["input_shape"]), cfg["seed"]
            )
        else:
            vid = cfg["test_volume_id"]
            r = spec.set_index("volume_id").loc[vid]
            pred = open_volume(r.prediction_path)
            if pred.ndim != 3 or not set(np.unique(pred)) <= {0, 1, 2, 3}:
                raise ValueError("Invalid UroCell prediction")
            candidates = {}
            for (cid, ratio) in [(1, 0.15), (2, 0.03), (3, 0.03)]:
                rows = centers.candidates_for_class(
                    pred, cid, tuple(cfg["input_shape"]), (4, 12, 12), ratio
                )
                candidates[cid] = rows.sort_values(
                    ["grid_z", "grid_y", "grid_x", "center_z", "center_y", "center_x"]
                ).reset_index(drop=True)
            quota = (
                min(200, min((len(rows) for rows in candidates.values()))) // 10 * 10
            )
            if quota < 50:
                raise ValueError("Insufficient test candidate capacity")
            parts = []
            for (cid, rows) in candidates.items():
                rng = np.random.default_rng(centers.stable_seed(cfg["seed"], cid))
                part = rows.iloc[
                    np.sort(rng.choice(len(rows), size=quota, replace=False))
                ].copy()
                part["volume_id"] = vid
                part["split"] = "test"
                part["candidate_id"] = [
                    f"{vid}:c{cid}:z{int(r.center_z):03d}:y{int(r.center_y):03d}:x{int(r.center_x):03d}"
                    for r in part.itertuples()
                ]
                parts.append(part)
            result = (
                pd.concat(parts, ignore_index=True)
                .sort_values(["source_class_id", "candidate_id"])
                .reset_index(drop=True)
            )
            result["stage2_id"] = [
                f"uro_test_r005_q1648_c{int(cid)}_{i:04d}"
                for (i, cid) in enumerate(result.source_class_id)
            ]
        result[CENTERS].to_csv(work / "centers.csv", index=False)
        write_json(
            work / "sampling.json",
            dict(
                passed=True,
                profile="urocell",
                split=split,
                seed=cfg["seed"],
                gt_read=False,
            ),
        )
    return final


def sample(cfg, spec, out, split):
    if cfg["profile"] == "betaseg":
        return sample_betaseg(cfg, spec, out)
    if cfg["profile"] == "urocell":
        return sample_urocell(cfg, spec, out, split)
    raise ValueError(
        "Supply your dataset-specific prediction-only centers through prepare --centers"
    )
