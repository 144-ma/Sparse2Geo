# Environment

From the repository root, install Stage II and its dependencies with Python 3.10–3.12.

```bash
python -m pip install -e ".[stage2]"
```

The table lists the recorded versions of four Stage II dependencies. Choose a PyTorch build compatible with your GPU and driver.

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
