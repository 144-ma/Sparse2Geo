# Detailed usage

Stage I trains an initial segmenter from sparse pixel supervision, constructs a fixed geometric teacher from development-set predictions, and independently trains a final segmenter with SDF regression and boundary consistency constraints.

## Layout

| Location | Contents |
| --- | --- |
| `src/sparse2geo_stage1/models/`, `modules/` | Shared LVAE, semantic/SDF branches, and losses |
| `src/sparse2geo_stage1/config/`, `dataloaders/` | Configuration, data loading, and sparse sampling |
| Other modules in `src/sparse2geo_stage1/` | Training, prediction, aggregation, teacher construction, evaluation, and CLI |
| `configs/betaseg/`, `configs/urocell/` | Initial and final Full-SDF configurations, including path templates, splits, and sampling parameters |
| `scripts/` | Data preparation, three-view aggregation, stage execution, and environment export |
| `third_party/u_segment3d/` | Separate u-Segment3D 0.1.4 source code and GPL license |
| `environments/` | Dependency constraints and documentation for the two environments |

The initial model generates the geometric teacher; the final model is trained independently. Both belong to the Stage I workflow.

## Installation

The target platform is Linux/CUDA. The original experiment used Python 3.10. Training and aggregation use separate environments. Read [Environment](../environments/README.md) first.

From the repository root, run:

```bash
/path/to/epsilon_seg/bin/python -m pip install --no-deps -e .
/path/to/u_segment3d/bin/python -m pip install --no-deps -e third_party/u_segment3d
```

The stage runner adds the repository's `src` directory to the search path in both environments. PyTorch Lightning is not required in the geometry environment. The environments have different dependency versions and should be installed separately.

## Complete workflow

1. Prepare ZYX TIFFs and mutually exclusive semantic labels as described in [Data](DATA.md).
2. Initialize configurations for the initial model, Full-SDF model, and per-volume inference.
3. Train the initial model from scratch without SDF supervision, using only the supervised phase.
4. Predict all three development volumes with the initial model.
5. Reslice the class 2 binary mask of each prediction volume along XY/XZ/YZ and aggregate the views.
6. Fix the aggregated mask and compute an unnormalized SDF, positive inside, negative outside, and clipped to ±16.
7. Independently train the final Full-SDF model from scratch, with both geometric loss weights set to 0.05.
8. Predict and evaluate the held-out test volume. Training and teacher construction do not use the test volume.

The same script supports both profiles. The run directory must differ from the raw data directory:

```bash
python scripts/run_pipeline.py \
  --profile betaseg \
  --data-root /data/betaseg_exclusive \
  --run-root /work/sparse2geo/betaseg_seed42 \
  --train-python /path/to/epsilon_seg/bin/python \
  --geometry-python /path/to/u_segment3d/bin/python \
  --stage initialize
```

Next, set `--stage` to `initial`, `teacher-predict`, `aggregate`, `teacher`, `fullsdf`, `predict`, and `evaluate` in sequence, keeping the path arguments unchanged. Use `--stage all` for a complete run in a new directory; execute individual stages for an existing directory. The runner requires PyYAML and can be launched with the training environment's Python.

For UroCell, use `--profile urocell --data-root /data/urocell/selected_3class`.

Run individual input checks:

```bash
python -m sparse2geo_stage1 check --experiment /work/sparse2geo/betaseg_seed42/initial/exp_config.yaml --data --include-test
python -m sparse2geo_stage1 check --experiment /work/sparse2geo/betaseg_seed42/fullsdf/exp_config.yaml --data
```

## Volume prediction

Use the generated per-volume configuration to predict one volume with an explicit checkpoint:

```bash
python -m sparse2geo_stage1 predict \
  --experiment /work/sparse2geo/betaseg_seed42/fullsdf_predict/high_c4/exp_config.yaml \
  --checkpoint /absolute/path/best_supervised.ckpt \
  --batch-size 512 --seed 42
```

The configuration identifies image and label paths, volume keys, and the prediction region. This entry point requires the configured label files because the data loader uses their ignored voxels to determine valid centers. Labels are not semantic targets for the model's forward prediction. If caching is enabled, keep the run's existing cache; a missing cache can trigger reconstruction from the configured development data. Prediction does not load geometric teacher masks or SDF files.

Boundary handling follows `prediction_padding` in the dataset configuration: BetaSeg excludes a 32-pixel border along each XY edge (`valid`); UroCell uses reflection padding for full-field prediction (`reflect`). Configured regions and ignored labels still apply, and unpredicted voxels are written as -1. The Z range is controlled separately.

Predictions are written as Zarr and TIFF under `outputs/exp_config/MODEL_NAME/predictions/CHECKPOINT_STEM/` relative to the per-volume experiment directory. Existing prediction directories are not overwritten. This command uses the same Lightning data loader, model prediction step, and writer as the complete workflow, with automatic GPU device selection and the configured precision.

LVAE inference includes stochastic sampling. Keep the seed, batch size, device count, precision, and prediction configuration fixed when repeating an experiment. Normalization uses the checkpoint statistics.

## Supported extensions

The shared framework supports single-channel ZYX volumes, 64×64 2D patches, and configurable class counts. New datasets use the file templates, development/test splits, and sampling budgets in `VolumeDatasetConfig`; see [Other datasets](EXTENDING.md). Other channel counts or patch dimensions require corresponding changes to the model and data loader.

See [Method](METHOD.md) for losses, validation selection, and coordinate conventions. See [Third-party notices](../THIRD_PARTY_NOTICES.md) for upstream sources and licenses.
