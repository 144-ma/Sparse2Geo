# Environment

From the repository root, create a separate environment for Stage II. In an existing training environment, start with the editable install command.

```bash
conda create -y -n sparse2geo-stage2 python=3.10 pip
conda activate sparse2geo-stage2
python -m pip install -e ".[stage2]"
python -m pip check
sparse2geo-stage2 --help
```

The optional extra installs NumPy, pandas, SciPy, scikit-learn, tifffile and PyTorch. For the recorded GPU build, install the PyTorch wheels from the [training instructions](README.md#training-and-inference) before the editable install.

For sampling, prediction and evaluation on volumes, see [Stage II usage](../docs/STAGE2.md). The table lists the recorded versions of four Stage II dependencies.

| Dependency | Version |
|---|---|
| PyTorch | 2.5.1+cu121 |
| NumPy | 2.0.1 |
| pandas | 2.3.2 |
| SciPy | 1.15.3 |

## Optional UroCell runtime settings

To use the UroCell experiment settings, export these variables before launching Python.

```bash
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
```

Set the training random seed with `seed` in the dataset configuration.
