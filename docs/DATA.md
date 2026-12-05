# Data and preprocessing

The datasets used in this study are publicly available from the [BetaSeg project page](https://betaseg.github.io/) and the [UroCell repository](https://github.com/MancaZerovnikMekuc/UroCell).

Training inputs are single-channel 3D TIFF arrays in Z, Y, X order. Labels range from 0 to K-1, with -1 indicating ignored voxels. Labels containing -1 must use a signed data type, not uint8. Class counts and volume shapes must be compatible with the model and teacher configuration.

## BetaSeg

The default layout is `DATA_ROOT/high_c1/high_c1_source.tif` and `high_c1_gt.tif`, with analogous paths for the other volumes. Use GT reconstructed with exclusive_v1. Development volumes are high_c1/c2/c3; the test volume is high_c4. Classes are 0: background/cytoplasm, 1: nucleus, 2: granules, and 3: mitochondria.

The reconstruction script reads the original inputs named membrane_full_mask, nucleus_mask, granules, and mitochondria_mask. BetaSeg reconstruction uses full 3D hole filling (`volume`) and labels voxels outside the membrane as -1:

```bash
python scripts/prepare_betaseg.py --raw-root /data/betaseg_raw \
  --out-clean /data/betaseg_clean --out-exclusive /data/betaseg_exclusive \
  --outside-label -1 --exclusive-fill-mode volume
```

In the exclusive output directory, `{key}_gt.tif` and `{key}_gt_exclusive_v1.tif` contain the same corrected labels. In the clean output directory, `{key}_gt.tif` contains labels before correction. Use the exclusive directory for training. The training pipeline reads prepared data and does not automatically run reconstruction.

## UroCell

The default layout is `DATA_ROOT/train/images/KEY.tif` and `train/labels/KEY.tif`; test volumes are stored under `test/images` and `test/labels`.

Development volumes are fib1-0-0-0, fib1-3-3-0, and fib1-4-3-0; the test volume is fib1-3-2-1. Classes are 0: background/other, 1: mitochondria, 2: endolysosome, and 3: fusiform vesicle.

```bash
python scripts/prepare_urocell.py --source /data/UroCell --output /data/urocell/selected_3class
```

The converter reads NIfTI files from the original `data/`, `mito/binary/`, `lyso/binary/`, and `fv/binary/` directories. It converts XYZ to ZYX and writes 256³ TIFFs. Overlap priority is endolysosome > mitochondria > fusiform vesicle. It also reports overlap counts. The converter requires nibabel.

## Splits and sparse sampling

The data module generates train_idx/val_idx within development volumes. The cache stores these indices and normalization statistics. Initial and final training share the same cache directory to avoid unintended changes to the split. Per-class, per-slice quotas are 33 for BetaSeg and 15/15/60/15 for UroCell. Boundary constraints, neighbor construction, and duplicate removal affect the number of valid samples, so these quotas are not exact final supervised-pixel counts or annotation percentages.

Use a new run/cache directory when changing data, classes, splits, or normalization. To repeat a particular experiment, preserve and reuse its split indices and normalization cache.

Teacher masks and SDFs must cover the complete development volumes and align voxel-for-voxel with the raw images and labels.
