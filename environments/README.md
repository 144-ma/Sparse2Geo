# Environment

Training/inference and geometric aggregation use separate environments. The following principal dependency versions are available from the original experiment records:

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

Runtime dependencies are managed by the external environments; `pyproject.toml` does not automatically install or upgrade them. In the prepared training environment, run `pip install --no-deps -e .`. In the geometry environment, run `pip install --no-deps -e third_party/u_segment3d`. PyTorch `+cu121` builds require a matching wheel source and a compatible GPU driver. Hardware, CUDA, and dependency changes may produce numerical differences.

## Recording an environment

Export installed versions from each environment:

```bash
/path/to/epsilon_seg/bin/python scripts/export_environment.py --output /work/environments/training
/path/to/u_segment3d/bin/python scripts/export_environment.py --output /work/environments/geometry
```

Output directories must not already exist. The script writes `environment.json` and `requirements-exact.txt` to record Python, package versions, and available CUDA information. A package list alone does not capture all system libraries and drivers.

## Data preparation dependency

`prepare_urocell.py` additionally requires nibabel. This is a separate data preparation dependency; its version in the original preparation environment is not recorded in the constraint files above. Already-converted TIFF inputs do not require nibabel.
