# Stage I: sparse-supervision segmentation

Sparse2Geo is a sparse-supervision segmentation tool for volumetric electron microscopy images. This repository provides the complete Stage I workflow: train a segmenter from sparse annotations, construct a fixed geometric teacher, and train the final model with joint semantic and geometric supervision.

BetaSeg and UroCell share the same model and processing workflow, selected through dataset configurations.

Models, data loading, training, prediction, and geometric teacher construction are implemented in `src/sparse2geo_stage1/` and exposed through the `sparse2geo` command.

Run the commands below from the repository root.

## Installation

The tool selects interpreters from two separate environments: the training environment for training and prediction, and the geometry environment for aggregation. See [Environment](../environments/README.md) for dependency versions and installation details.

```bash
/path/to/epsilon_seg/bin/python -m pip install --no-deps -e .
/path/to/u_segment3d/bin/python -m pip install --no-deps -e third_party/u_segment3d
```

Run subsequent commands in the training environment. You can also use that environment's `python -m sparse2geo_stage1` instead of `sparse2geo`.

## Configuration and execution

Prepare the inputs according to [Data](DATA.md), then copy and edit the [pipeline configuration](../configs/pipeline.yaml):

```yaml
profile: betaseg
data_root: /data/betaseg_exclusive
run_root: /work/sparse2geo/betaseg_seed42
train_python: /path/to/epsilon_seg/bin/python
geometry_python: /path/to/u_segment3d/bin/python
batch_size: 512
```

Run the complete workflow:

```bash
sparse2geo run --config configs/pipeline.yaml
```

The tool initializes configurations, trains the initial model, predicts development volumes, performs aggregation across three orthogonal views, constructs the teacher, trains the final model, and predicts and evaluates the test volume. All outputs are stored under `run_root`.

A complete run requires a new output directory. For an existing run directory, select a specific step with `--stage`, for example:

```bash
sparse2geo run --config configs/pipeline.yaml --stage fullsdf
```

This starts final-model training from scratch and requires the teacher outputs from earlier steps. It does not resume training from a checkpoint. See [Pipeline](PIPELINE.md) for stages, configuration precedence, and output locations.

For UroCell, set `profile` to `urocell` and specify the corresponding data and run directories. Each preset provides its dataset-specific training parameters. See [Other datasets](EXTENDING.md) for supported extensions and configuration.

## Predicting configured volumes

The complete workflow runs prediction automatically. To predict a configured volume separately, use the per-volume experiment configuration generated during initialization:

```bash
sparse2geo predict \
  --experiment /work/sparse2geo/betaseg_seed42/fullsdf_predict/high_c4/exp_config.yaml \
  --checkpoint /absolute/path/best_supervised.ckpt \
  --batch-size 512 --seed 42
```

The prediction data loader reads the image and label files specified in the configuration. Labels determine valid prediction locations, including ignored voxels; they do not provide semantic targets to the model during inference. Use the data and cache layout described in [Usage](USAGE.md).

Boundary handling follows the dataset configuration automatically; see [Volume prediction](USAGE.md). Outputs are written under the experiment's `outputs/` directory. Individual predictions and the complete workflow use the same prediction implementation.

## Documentation

- [Pipeline, configuration, and outputs](PIPELINE.md)
- [Data formats and preparation](DATA.md)
- [Method and training objectives](METHOD.md)
- [Detailed commands and supported usage](USAGE.md)
- [Third-party sources and licenses](../THIRD_PARTY_NOTICES.md)

The repository provides Stage I code and configurations, without raw data or pretrained weights. Prepare the data and train a model before using the resulting checkpoint for inference.

## Development tests

```bash
python -m unittest discover -s tests -v
```
