# Sparse2Geo · Stage II

Estimate regional segmentation quality from raw 3D images (Raw) and local signed distance fields (local SDFs) derived from Stage I segmentation predictions. The model outputs a quality score in `[0,1]` for ranking regions and prioritizing review.

The package includes candidate sampling, dataset construction, training, inference, and evaluation. The network uses **Raw + local SDF** without ClassID as an input. BetaSeg and UroCell share the same network and training implementation, with dataset-specific input dimensions and splits defined by configuration.

## Dataset configurations

| Setting | BetaSeg | UroCell |
|---|---|---|
| Input shape (Z, Y, X) | 32×96×96 | 16×48×48 |
| Evaluation core shape | 16×64×64 | 8×32×32 |
| SDF clipping distance | 16 | 8 |
| Development volumes | c1, c2, c3 | fib1-0-0-0, fib1-3-3-0, fib1-4-3-0 |
| Test volume | c4 | fib1-3-2-1 |

The local SDF is computed from the **predicted class mask** and divided by its clipping distance when loaded. Ground truth (GT) is used only to construct quality targets and evaluate predictions. The teacher SDF used in Stage I serves a different purpose; its normalization convention should not be substituted for the Stage II input normalization.

## Installation

Python 3.10–3.12 is required. Install from the project root:

```bash
python -m pip install -e ".[stage2]"
sparse2geo-stage2 --help
```

The same CLI is available through `python -m sparse2geo_stage2`. If all dependencies are already installed, use `python -m pip install --no-deps --no-build-isolation -e .`. See [Environment](../environments/STAGE2.md) for dependency versions and GPU runtime settings.

## Input paths

Edit `configs/betaseg_volumes.csv` or `configs/urocell_volumes.csv` to specify `raw_path`, `prediction_path`, and `gt_path` for each volume. All TIFF inputs must be spatially aligned **3D arrays in Z, Y, X order**. The tool does not automatically resample volumes or reorder axes.

Both absolute and relative paths are supported. Relative paths are resolved against the **directory containing the CSV file**. Replace the `data/...` placeholders in the templates. Sampling, input preparation, and inference do not read GT; `gt_path` may be empty when running only these steps.

## Dataset construction and training

Run the following commands from the project root. `--config betaseg` loads the built-in configuration. For UroCell development data, replace `betaseg` with `urocell` in the configuration name, input paths, and output directories.

```bash
sparse2geo-stage2 sample --config betaseg --volume-spec configs/betaseg_volumes.csv --split development --out-dir runs/betaseg/sampling
sparse2geo-stage2 prepare --config betaseg --volume-spec configs/betaseg_volumes.csv --split development --centers runs/betaseg/sampling/centers.csv --out-dir runs/betaseg/development_inputs
sparse2geo-stage2 targets --pool runs/betaseg/development_inputs --volume-spec configs/betaseg_volumes.csv --out-dir runs/betaseg/development_targets
sparse2geo-stage2 train --config betaseg --dataset runs/betaseg/development_targets --out-dir runs/betaseg/model
```

`sample` generates candidates and region centers from the current Stage I predictions. `prepare` reads the resulting CSV through the required `--centers` argument and creates Raw and local SDF crops. `targets` reads development-set GT separately to compute class-conditional Dice within the evaluation core. Invalid BetaSeg targets are excluded from the training table.

Repeat sampling and dataset construction whenever the data or Stage I predictions change. Reuse centers only with the same data and predictions from which they were generated. Raw images, predictions, and GT must remain spatially aligned.

## Test inference and evaluation

After training, evaluate using the best checkpoint saved by the training command:

```bash
sparse2geo-stage2 test --config betaseg --volume-spec configs/betaseg_volumes.csv --centers runs/betaseg/sampling/centers.csv --checkpoint runs/betaseg/model/best_region_quality_model.pt --out-dir runs/betaseg/test
```

The BetaSeg sampling output above contains both development and test centers. For UroCell, sample the test volume separately before evaluation:

```bash
sparse2geo-stage2 sample --config urocell --volume-spec configs/urocell_volumes.csv --split test --out-dir runs/urocell/test_sampling
sparse2geo-stage2 test --config urocell --volume-spec configs/urocell_volumes.csv --centers runs/urocell/test_sampling/centers.csv --checkpoint runs/urocell/model/best_region_quality_model.pt --out-dir runs/urocell/test
```

Adjust `--centers` and `--checkpoint` when using custom output directories.

Outputs are saved as `predictions/predictions.csv` and `evaluation/metrics.json` within the specified output directory. The command prepares test inputs, predicts quality, and evaluates against GT in that order.

For inference without GT, run the steps separately:

```bash
sparse2geo-stage2 prepare --config betaseg --volume-spec configs/betaseg_volumes.csv --split test --centers runs/betaseg/sampling/centers.csv --out-dir runs/betaseg/test_inputs
sparse2geo-stage2 predict --pool runs/betaseg/test_inputs --checkpoint runs/betaseg/model/best_region_quality_model.pt --out-dir runs/betaseg/test_predictions
```

The standalone `targets` and `evaluate` commands support processing existing outputs; see `--help` for their arguments. Existing output directories are not overwritten. Use a new output directory when rerunning a command.

## Resampling

```bash
sparse2geo-stage2 sample --config betaseg --volume-spec configs/betaseg_volumes.csv --split development --out-dir runs/betaseg/new_sampling
sparse2geo-stage2 prepare --config betaseg --volume-spec configs/betaseg_volumes.csv --split development --centers runs/betaseg/new_sampling/centers.csv --out-dir runs/betaseg/new_inputs
```

BetaSeg uses the Z-axis segments configured for the original experiment in `src/sparse2geo_stage2/resources/betaseg_segments.csv`. Candidates and centers are regenerated from the current predictions within these segments. Sampling uses a shared random number stream across volumes and splits: one `sample` call generates train/val/test centers, and `prepare --split` selects the required subset. Outputs include the center table and corresponding crops.

For UroCell, `sample --split development` regenerates the prediction-derived candidate atlas, selects validation slabs according to candidate capacity, allocates quotas, and samples centers. `sample --split test` generates test candidates independently. The input shape is 16×48×48. Candidate counts, center coordinates, and quality targets depend on the segmentation predictions.

## Other datasets

The shared `prepare → targets → train → predict → evaluate` workflow supports other volume IDs. Copy a configuration file, set `profile` to a custom name, and update the development/test volume IDs, input shape, core shape, and related settings. Select the file with `--config path/to/custom.json`.

Provide a CSV of prediction-derived centers with these columns:

```text
stage2_id,volume_id,split,source_class_id,center_z,center_y,center_x
```

`split` must be `train`, `val`, or `test`. Centers use zero-based voxel indices; even-sized crops cover `[center-size/2, center+size/2)`. Ensure spatial separation between training and validation regions when constructing the center table. The framework does not infer a split strategy for arbitrary datasets. The built-in samplers implement the respective dataset protocols.

Training and evaluation currently support **three semantic classes with IDs 1/2/3 and background ID 0; -1 denotes unknown GT**. The generic data interface uses the BetaSeg rules for unknown GT. New datasets require their own center CSV rather than coordinates generated from different predictions. Class IDs are used to construct SDFs and group evaluation metrics, but are not network inputs.

## Method and layout

See [Method](STAGE2_METHOD.md) for region SDFs, supervision targets, network architecture, and training settings.

```text
src/sparse2geo_stage2/   Models, data processing, training, and inference
configs/                Dataset configurations and input path templates
environments/           Dependencies and runtime settings
docs/                   Method documentation
tests/                  Workflow tests
```

Stage I connects to this tool through segmentation TIFFs. This repository provides source code and configurations, without raw volumes or pretrained weights. Train a model with `train`, then pass the resulting checkpoint to `--checkpoint` for inference.

## Development tests

```bash
python -m unittest discover -s tests -v
```
