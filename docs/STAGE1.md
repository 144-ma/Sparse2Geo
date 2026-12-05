# Stage I: sparse-supervision segmentation

Stage I trains a segmenter for volumetric electron microscopy images from sparse annotations. To predict the held-out BetaSeg or UroCell volume with the final model, use the checkpoint and command for your dataset. [Pretrained checkpoints and prediction commands](../pretrained/stage1/README.md)

## Installation

Run commands from the repository root on Linux with CUDA. Install Sparse2Geo in the prepared training environment, which also runs prediction. The original experiments used Python 3.10. [Environment setup](../environments/README.md)

```bash
/path/to/epsilon_seg/bin/python -m pip install --no-deps -e .
```

To train the full workflow, also install the aggregation backend in the geometry environment.

```bash
/path/to/u_segment3d/bin/python -m pip install --no-deps -e third_party/u_segment3d
```

Run `sparse2geo` or `python -m sparse2geo_stage1` in the training environment.

## Training

Prepare the image and label TIFFs, then edit `configs/pipeline.yaml`. Set `profile` to `betaseg` or `urocell`, point `data_root` to the prepared data, choose a new `run_root` for outputs, and set the paths to both Python interpreters. [Data preparation](DATA.md) · [Example configuration](../configs/pipeline.yaml)

```bash
sparse2geo run --config configs/pipeline.yaml
```

The initial model predicts the development volumes. The pipeline aggregates these predictions to construct the geometric teacher, trains the final model from scratch, and evaluates it on the held-out volume. To customize training or run individual stages, see the [pipeline reference](PIPELINE.md).

## Volume prediction

For a model you trained, use the per-volume configuration generated during initialization and the corresponding checkpoint. The example below predicts the held-out BetaSeg volume.

```bash
sparse2geo predict \
  --experiment /work/sparse2geo/betaseg_seed42/fullsdf_predict/high_c4/exp_config.yaml \
  --checkpoint /work/sparse2geo/betaseg_seed42/fullsdf/checkpoints/exp_config/betaseg_fullsdf_seed42/best_supervised.ckpt \
  --batch-size 512 --seed 42
```

The loader reads the image TIFF and uses the label TIFF to locate valid voxels. BetaSeg excludes 32 pixels along each XY edge. UroCell uses reflection padding to cover the full XY field. The held-out prediction configurations cover all Z slices. Voxels outside the prediction domain are saved as `-1`.

The segmenter uses normalization statistics stored in the checkpoint. For repeat predictions, use the same seed, batch size, GPU count, precision, and configuration because the model samples latent variables. When a configuration enables caching, reuse its cache to avoid rebuilding it from development data.

The Zarr volume and segmentation TIFF are saved beside the experiment YAML under `outputs/exp_config/MODEL_NAME/predictions/CHECKPOINT_STEM/`. The TIFF uses the volume key as its filename, for example `high_c4.tif`. Each prediction run requires a fresh output directory.

For the segmentation losses, adapting the model to another dataset, or using its predictions for quality estimation, see the [Stage I method](METHOD.md), [other datasets](EXTENDING.md), and [Stage I to Stage II guide](CONNECTING_STAGES.md).
