# Environment

The project supports Python 3.10–3.12 and depends on PyTorch, NumPy, pandas, SciPy, scikit-learn, and tifffile. See `pyproject.toml` for the dependency list.

The following versions are available from the original experiment records:

| Dependency | Version |
|---|---|
| PyTorch | 2.5.1+cu121 |
| NumPy | 2.0.1 |
| pandas | 2.3.2 |
| SciPy | 1.15.3 |

The original records do not establish exact versions for scikit-learn and tifffile, so this table is not a complete dependency lock. Choose a PyTorch build compatible with your Python version, GPU, and driver. Dependency or hardware changes may produce numerical differences.

## UroCell runtime settings

To use the original runtime settings, set these variables before launching Python:

```bash
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
```

The original BetaSeg job did not explicitly set these variables. The training random seed is specified by `seed` in the dataset configuration.
