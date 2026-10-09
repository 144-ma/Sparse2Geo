# Connecting Stage I and Stage II

Stage II takes segmentation TIFFs produced by the final Stage I model. Raw images, predictions, and labels must be spatially aligned 3D arrays in Z, Y, X order, with the same class IDs as the dataset configuration.

## Generate final-model development predictions

The complete Stage I pipeline predicts development volumes with the initial model for teacher construction. Its final prediction step covers the test volume. Stage II additionally needs the final model's predictions for each development volume.

After final-model training, use the generated `fullsdf_predict` configurations and the final checkpoint. Run these commands from the repository root in the Stage I training environment. Set the paths to your run directory and checkpoint.

For BetaSeg:

```bash
STAGE1_RUN=/work/sparse2geo/betaseg_seed42
FINAL_CHECKPOINT="$STAGE1_RUN/fullsdf/checkpoints/exp_config/betaseg_fullsdf_seed42/best_supervised.ckpt"
for KEY in high_c1 high_c2 high_c3; do
  sparse2geo predict \
    --experiment "$STAGE1_RUN/fullsdf_predict/$KEY/exp_config.yaml" \
    --checkpoint "$FINAL_CHECKPOINT" --batch-size 512 --seed 42
done
```

For UroCell:

```bash
STAGE1_RUN=/work/sparse2geo/urocell_seed42
FINAL_CHECKPOINT="$STAGE1_RUN/fullsdf/checkpoints/exp_config/urocell_fullsdf_seed42/best_supervised.ckpt"
for KEY in fib1-0-0-0 fib1-3-3-0 fib1-4-3-0; do
  sparse2geo predict \
    --experiment "$STAGE1_RUN/fullsdf_predict/$KEY/exp_config.yaml" \
    --checkpoint "$FINAL_CHECKPOINT" --batch-size 512 --seed 42
done
```

The test prediction is already produced by the complete Stage I pipeline. If running steps individually, also predict the test volume with the same final checkpoint. Adjust the checkpoint path if the `model_name` field differs in an existing run.

Predictions from these commands are stored at:

```text
RUN_ROOT/fullsdf_predict/KEY/outputs/exp_config/MODEL_NAME/predictions/best_supervised/KEY.tif
```

This path assumes a checkpoint named `best_supervised.ckpt`; the prediction directory uses the checkpoint stem. The `MODEL_NAME` is read from the generated per-volume training configuration.

## Fill the Stage II volume CSV

Edit `configs/betaseg_volumes.csv` or `configs/urocell_volumes.csv`. Keep the configured volume IDs and set paths to the actual files:

| CSV field | Input |
| --- | --- |
| `raw_path` | Prepared raw TIFF used for Stage I |
| `prediction_path` | Final Stage I semantic prediction TIFF |
| `gt_path` | Corresponding semantic GT TIFF, used for quality targets and evaluation |

BetaSeg uses different volume ID strings across the two stages:

| Stage I key | Stage II volume ID |
| --- | --- |
| `high_c1` | `c1` |
| `high_c2` | `c2` |
| `high_c3` | `c3` |
| `high_c4` | `c4` |

The TIFF files do not need renaming: a CSV row with `volume_id=c1` can point directly to the `high_c1.tif` prediction. UroCell uses the same volume IDs in both stages.

CSV paths may be absolute or relative to the CSV file's directory. Replace all example paths. See [Stage I data preparation](DATA.md) for raw and GT locations and class labels. Prediction output geometry remains unchanged; preserve invalid prediction voxels and the dataset-specific boundary handling.

## Build the quality dataset

Follow [Stage II usage](STAGE2.md) to sample centers, prepare Raw and local SDF crops, compute GT-based quality targets, and train the quality model. Rebuild centers and crops when segmentation predictions change.

Stage II computes its local SDF from each predicted class mask inside the input crop. Stage I teacher SDF files are not Stage II input SDF files. GT is used for quality targets and evaluation; it is not a Stage II input channel or a source for candidate selection.
