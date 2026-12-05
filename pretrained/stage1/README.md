# Stage I segmentation checkpoints

Place each checkpoint in `pretrained/stage1/` and use the matching configuration.

| Dataset | Checkpoint | Held-out volume | Prediction configuration |
| --- | --- | --- | --- |
| BetaSeg | `BetaSeg.ckpt` | `high_c4` | [predict_high_c4/exp_config.yaml](../../configs/betaseg/predict_high_c4/exp_config.yaml) |
| UroCell | `UroCell.ckpt` | `fib1-3-2-1` | [predict_fib1-3-2-1/exp_config.yaml](../../configs/urocell/predict_fib1-3-2-1/exp_config.yaml) |

Run from the repository root in the [Stage I training environment](../../environments/README.md). The configurations reuse the final Full-SDF model settings and read only the held-out image and its label TIFF. The loader uses the labels to locate valid voxels. Set `data_dir` in the corresponding `dataset.yaml` if your prepared data are elsewhere. [Data preparation](../../docs/DATA.md)

| Dataset | Image | Labels |
| --- | --- | --- |
| BetaSeg | `data/betaseg/high_c4/high_c4_source.tif` | `data/betaseg/high_c4/high_c4_gt.tif` (exclusive_v1) |
| UroCell | `data/urocell/test/images/fib1-3-2-1.tif` | `data/urocell/test/labels/fib1-3-2-1.tif` |

```bash
sparse2geo predict --experiment configs/betaseg/predict_high_c4/exp_config.yaml --checkpoint pretrained/stage1/BetaSeg.ckpt --batch-size 512 --seed 42
sparse2geo predict --experiment configs/urocell/predict_fib1-3-2-1/exp_config.yaml --checkpoint pretrained/stage1/UroCell.ckpt --batch-size 512 --seed 42
```

Each command writes a segmentation TIFF named for the held-out volume under `outputs/` beside its experiment YAML.

## Segmentation slices shown in Figure 2

Use the same NumPy index on the prepared image, ground-truth labels, and prediction to select the view shown in each panel. TIFF volumes are in `(z, y, x)` order. Indices start at zero and slice stops are exclusive.

| Panel | Dataset and held-out volume | NumPy index | Displayed region |
| --- | --- | --- | --- |
| Fig. 2(a) | BetaSeg `high_c4` | `volume[626, 43:521, 56:1058]` | XY crop, 1002 pixels wide by 478 high |
| Fig. 2(b) | UroCell `fib1-3-2-1` | `volume[116, :, :]` | Full 256 × 256 XY slice |
