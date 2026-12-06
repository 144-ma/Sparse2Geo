# Stage I installation

For pretrained prediction, follow **Training and inference**. For end-to-end training, also follow **Geometry**. The commands below run from the checkout root on Linux x86-64 with Conda and an NVIDIA GPU. The archived experiment records identify CPython 3.10 wheels. The GPU driver must support the [PyTorch CUDA 12.1 build](https://pytorch.org/get-started/previous-versions/#v251).

## Training and inference

```bash
conda create -y -n sparse2geo-train python=3.10 pip
conda activate sparse2geo-train
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environments/training-requirements.txt -e .
python -m pip check
python -c "from sparse2geo_stage1.models import LVAEModel; from sparse2geo_stage1.dataloaders.datamodules import EPSSegDataModule"
python -c "import torch; print(torch.__version__, torch.ones(1, device='cuda').item())"
sparse2geo check --experiment configs/betaseg/predict_high_c4/exp_config.yaml
```

The GPU check should print the torch build and `1.0`. The final command reads the experiment configuration and prints the class count and SDF settings. Use Linux for the released BetaSeg and UroCell checkpoints: both contain Python `PosixPath` metadata that the native Windows loader cannot deserialize. For prediction on a released volume, follow the [checkpoint, input TIFF and output instructions](../pretrained/stage1/README.md).

## Geometry

Make a C/C++ compiler available if pip needs to build the recorded scikit-fmm release from source on Linux. [scikit-fmm release files](https://pypi.org/project/scikit-fmm/2025.6.23/#files)

The recorded environment uses a CUDA 12.1 PyTorch wheel and a CUDA 11.x CuPy wheel. For this combination, make a CUDA 11.2–11.8 toolkit with NVRTC available to CuPy, e.g. via your cluster's CUDA 11.8 module. The CUDA version displayed by `nvidia-smi` describes driver capability. Check that CuPy can compile and run a kernel with the command below. [CuPy installation guide](https://docs.cupy.dev/en/v13.6.0/install.html)

```bash
conda create -y -n sparse2geo-geometry python=3.10 pip
conda activate sparse2geo-geometry
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environments/geometry-requirements.txt -e .
python -m pip check
python -c "from segment3D import usegment3d; import cupy as cp; print((cp.arange(4) ** 2).sum().item())"
```

Expected output for the CuPy calculation is `14`. For a functional check with a Stage I prediction, pass a ZYX integer-label TIFF containing class 2 and choose a fresh output directory:

```bash
python -m sparse2geo_stage1.aggregation --pred /path/to/prediction.tif --class-id 2 --output-dir runs/geometry-check
```

Look for `aggregated_binary.tif` and `summary.json` in that directory. For the full pipeline, use `python -c "import sys; print(sys.executable)"` in each environment and copy the two paths into `train_python` and `geometry_python` in [pipeline.yaml](../configs/pipeline.yaml).

## Recorded versions

| Dependency | Training/inference | Aggregation |
| --- | --- | --- |
| torch | 2.5.1+cu121 | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 | 0.20.1+cu121 |
| numpy | 2.0.1 | 1.26.4 |
| scipy | 1.15.3 | 1.13.1 |
| lightning | 2.6.1 | Not required |
| pydantic | 2.13.4 | Not required |
| zarr | 2.18.3 | Not required |
| cellpose | Not required | 3.1.1.3 |
| cupy-cuda11x | Not required | 13.6.0 |

`training-known-constraints.txt` and `geometry-known-constraints.txt` contain known version constraints for the training and geometry environments, respectively. They are not complete installation lists or lockfiles. Some dependency versions and the Python patch version are unspecified in the original records.

The [training requirements](training-requirements.txt) list runtime packages for Stage I. The [geometry requirements](geometry-requirements.txt) install the bundled backend with its declared dependencies and use the recorded geometry constraints. Pip resolves dependencies without a recorded pin. Hardware, CUDA and package builds may affect numerical results.

## Data preparation dependency

For conversion from the original UroCell files, run `python -m pip install nibabel` in the training environment before running `scripts/prepare_urocell.py`. Its original version was not recorded. For prepared TIFF inputs, skip this step.
