from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import tifffile
import torch
from sparse2geo_stage2.data import prepare, targets, validate_centers
from sparse2geo_stage2.inference import predict, evaluate
from sparse2geo_stage2.io import config, read_json
from sparse2geo_stage2.model import RegionQualityCNN


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = config("betaseg")
        self.cfg.update(
            input_shape=[8, 16, 16],
            core_shape=[4, 8, 8],
            development_volume_ids=["dev"],
            test_volume_id="heldout",
        )
        torch.set_num_threads(2)

    def tearDown(self):
        self.temp.cleanup()

    def test_gt_free_inference_and_evaluation(self):
        r = self.root
        raw = np.random.default_rng(42).integers(
            0, 256, size=(16, 24, 96), dtype=np.uint8
        )
        pred = np.broadcast_to(
            np.repeat(np.array([1, 2, 3], np.int16), 32)[None, None, :], raw.shape
        ).copy()
        tifffile.imwrite(r / "raw.tif", raw)
        tifffile.imwrite(r / "prediction.tif", pred)
        # gt.tif deliberately does not exist during preparation and inference.
        pd.DataFrame(
            [
                dict(
                    volume_id="heldout",
                    raw_path="raw.tif",
                    prediction_path="prediction.tif",
                    gt_path="gt.tif",
                )
            ]
        ).to_csv(r / "volumes.csv", index=False)
        rows = [
            dict(
                stage2_id=f"test_{cid}",
                volume_id="heldout",
                split="test",
                source_class_id=cid,
                center_z=8,
                center_y=12,
                center_x=x,
            )
            for cid, x in [(1, 16), (2, 48), (3, 80)]
        ]
        pd.DataFrame(rows).to_csv(r / "centers.csv", index=False)
        torch.save(
            dict(
                model_state=RegionQualityCNN().state_dict(),
                input_mode="raw_local_sdf",
                use_class_id=False,
                target_shape=(8, 16, 16),
                sdf_clip=16,
            ),
            r / "model.pt",
        )
        pool = prepare(
            self.cfg, r / "volumes.csv", r / "centers.csv", "test", r / "pool"
        )
        changed = torch.load(r / "model.pt", weights_only=True)
        changed["target_shape"] = (16, 16, 16)
        torch.save(changed, r / "changed.pt")
        with self.assertRaises(ValueError):
            predict(pool, r / "changed.pt", r / "wrong_geometry", device="cpu")
        output = predict(pool, r / "model.pt", r / "prediction", device="cpu")
        self.assertFalse((output / "prediction_lock.json").exists())
        with self.assertRaises(FileNotFoundError):
            targets(pool, r / "volumes.csv", r / "missing_gt")
        tifffile.imwrite(r / "gt.tif", pred)
        labeled = targets(pool, r / "volumes.csv", r / "labels")
        result = evaluate(output / "predictions.csv", labeled, r / "evaluation")
        self.assertEqual(read_json(result / "metrics.json")["regions"], 3)
        # The public test command performs the same computation as the separate commands.
        from sparse2geo_stage2.cli import main
        from sparse2geo_stage2.io import argv, write_json

        write_json(r / "config.json", self.cfg)
        with argv(
            [
                "test",
                "--config",
                r / "config.json",
                "--volume-spec",
                r / "volumes.csv",
                "--centers",
                r / "centers.csv",
                "--checkpoint",
                r / "model.pt",
                "--out-dir",
                r / "automatic",
                "--device",
                "cpu",
            ]
        ):
            main()
        self.assertEqual(
            read_json(r / "automatic/evaluation/metrics.json"),
            read_json(result / "metrics.json"),
        )
        predictions = pd.read_csv(output / "predictions.csv")
        predictions.loc[0, "stage2_id"] = "unknown_region"
        predictions.to_csv(r / "mismatched.csv", index=False)
        with self.assertRaises(ValueError):
            evaluate(r / "mismatched.csv", labeled, r / "mismatched")
        predictions.loc[0, "stage2_id"] = predictions.loc[1, "stage2_id"]
        predictions.to_csv(r / "duplicates.csv", index=False)
        with self.assertRaises(ValueError):
            evaluate(r / "duplicates.csv", labeled, r / "duplicates")

    def test_urocell_sampling_uses_current_predictions(self):
        from sparse2geo_stage2.sampling.pipeline import sample

        cfg = config("urocell")
        prediction = np.broadcast_to(
            np.repeat(np.array([1, 2, 3], np.int16), 64)[None, None, :], (32, 96, 192),
        ).copy()
        path = self.root / "prediction.tif"
        tifffile.imwrite(path, prediction)
        spec = self.root / "volumes.csv"
        pd.DataFrame(
            [
                dict(
                    volume_id=cfg["test_volume_id"],
                    raw_path="",
                    prediction_path=str(path),
                    gt_path="",
                )
            ]
        ).to_csv(spec, index=False)
        first = sample(cfg, spec, self.root / "first", "test")
        repeated = sample(cfg, spec, self.root / "repeated", "test")
        a = pd.read_csv(first / "centers.csv")
        pd.testing.assert_frame_equal(a, pd.read_csv(repeated / "centers.csv"))
        tifffile.imwrite(path, np.roll(prediction, 64, axis=2))
        changed = sample(cfg, spec, self.root / "changed", "test")
        b = pd.read_csv(changed / "centers.csv")
        self.assertFalse(a.equals(b))
        current = tifffile.imread(path)
        for row in b.itertuples():
            self.assertEqual(
                int(current[row.center_z, row.center_y, row.center_x]),
                row.source_class_id,
            )

    def test_preparation_requires_explicit_centers(self):
        with self.assertRaisesRegex(ValueError, "--centers"):
            prepare(
                self.cfg, self.root / "volumes.csv", None, "test", self.root / "pool"
            )
        self.assertFalse((self.root / "pool").exists())

    def test_reject_test_volume_in_development_and_duplicate_ids(self):
        row = dict(
            stage2_id="one",
            volume_id="heldout",
            split="train",
            source_class_id=1,
            center_z=4,
            center_y=8,
            center_x=8,
        )
        with self.assertRaises(ValueError):
            validate_centers(pd.DataFrame([row]), self.cfg, "development")
        row.update(volume_id="dev")
        with self.assertRaises(ValueError):
            validate_centers(pd.DataFrame([row, row]), self.cfg, "development")


if __name__ == "__main__":
    unittest.main()
