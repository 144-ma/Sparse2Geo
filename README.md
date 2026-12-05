# Sparse2Geo

Sparse2Geo combines sparse-supervision segmentation of volumetric electron microscopy images with regional segmentation-quality estimation.

- **Stage I** trains a segmenter from sparse annotations, constructs a fixed geometric teacher, and trains the final segmenter with semantic and geometric supervision.
- **Stage II** estimates regional segmentation quality from raw images and local signed distance fields computed from Stage I predictions.

BetaSeg and UroCell use the same model and workflow within each stage, with dataset-specific configurations. The repository includes source code, configurations, and data preparation tools. For inference with the final segmentation models, see [Stage I checkpoints and prediction configurations](pretrained/stage1/README.md).

Download the BetaSeg and UroCell test images and reference labels from the [v1.0.0 release](https://github.com/144-ma/Sparse2Geo/releases/tag/v1.0.0).

## Installation

Python 3.10–3.12 is required. Run commands from the repository root.

Stage I uses separate training and geometry environments. Prepare the dependencies described in [Stage I environment](environments/README.md), then install:

```bash
/path/to/epsilon_seg/bin/python -m pip install --no-deps -e .
/path/to/u_segment3d/bin/python -m pip install --no-deps -e third_party/u_segment3d
```

Both `sparse2geo` and `sparse2geo-stage2` are installed by the root package. Stage II can run in the training environment if its dependencies are available, or in a separate environment. To install Stage II dependencies in a separate environment:

```bash
python -m pip install -e ".[stage2]"
```

For an environment with dependencies already installed, use `python -m pip install --no-deps -e .`. See [Stage II environment](environments/STAGE2.md) for recorded versions and runtime settings. Installing the optional dependencies does not reproduce the recorded experiment environment automatically.

## Stage I: segmentation

Prepare the data as described in [Data preparation](docs/DATA.md). Edit [configs/pipeline.yaml](configs/pipeline.yaml) with your data, output, and interpreter paths, then run in the training environment:

```bash
sparse2geo run --config configs/pipeline.yaml
```

Set `profile` to `betaseg` or `urocell`. The command runs initial training, development-volume prediction, geometric aggregation, teacher construction, final training, and test prediction and evaluation. See [Stage I usage](docs/STAGE1.md) for individual commands and input requirements.

## Connect the stages

Stage II reads the final segmenter's TIFF predictions. Generate final-model predictions for the development volumes as well as the test volume, then set `raw_path`, `prediction_path`, and `gt_path` in the corresponding volume CSV. See [Connecting the stages](docs/CONNECTING_STAGES.md) for commands, output locations, and volume ID mapping.

Stage II region centers and quality targets are generated from the current predictions. Regenerate them if the predictions change. The Stage I teacher SDF and the Stage II local input SDF have different definitions and normalization conventions.

## Stage II: quality estimation

After setting the input paths in [configs/betaseg_volumes.csv](configs/betaseg_volumes.csv), run:

```bash
sparse2geo-stage2 sample --config betaseg --volume-spec configs/betaseg_volumes.csv --split development --out-dir runs/betaseg/sampling
sparse2geo-stage2 prepare --config betaseg --volume-spec configs/betaseg_volumes.csv --split development --centers runs/betaseg/sampling/centers.csv --out-dir runs/betaseg/development_inputs
sparse2geo-stage2 targets --pool runs/betaseg/development_inputs --volume-spec configs/betaseg_volumes.csv --out-dir runs/betaseg/development_targets
sparse2geo-stage2 train --config betaseg --dataset runs/betaseg/development_targets --out-dir runs/betaseg/model
```

See [Stage II usage](docs/STAGE2.md) for UroCell commands, test sampling and evaluation, inference without GT, and other datasets. Use a new output directory for a new run.

## Documentation

| Topic | Documentation |
| --- | --- |
| Stage I data preparation | [Data](docs/DATA.md) |
| Stage I commands and pipeline | [Usage](docs/STAGE1.md), [Pipeline](docs/PIPELINE.md) |
| Stage I model and objectives | [Method](docs/METHOD.md) |
| Stage I to Stage II inputs | [Connecting the stages](docs/CONNECTING_STAGES.md) |
| Stage II commands | [Usage](docs/STAGE2.md) |
| Stage II model, sampling, and targets | [Method](docs/STAGE2_METHOD.md) |
| Third-party sources and licenses | [Notices](THIRD_PARTY_NOTICES.md) |

## Repository layout

```text
src/sparse2geo_stage1/          Stage I model, training, prediction, and geometric teacher
src/sparse2geo_stage2/   Stage II sampling, dataset construction, and quality model
configs/                Stage I YAML presets and Stage II JSON/CSV presets
scripts/                Data preparation and Stage I command wrappers
third_party/            Geometric aggregation backend and its license
licenses/               Third-party license texts
environments/           Dependency versions and runtime instructions
docs/                   Methods and usage
```
