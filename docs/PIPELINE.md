# Pipeline entry point

```bash
sparse2geo run --config configs/pipeline.yaml
```

By default, `run` executes all stages. Relative paths in the configuration are resolved against the YAML file's directory; explicit command-line paths are resolved against the current working directory. Command-line arguments override YAML values with the same name. Unknown configuration fields raise an error. Python interpreters may be specified as full paths or commands available on PATH.

| Stage | `--stage` | Main outputs |
| --- | --- | --- |
| Configuration initialization | `initialize` | `initial/`, `fullsdf/`, and per-volume prediction configurations |
| Initial training | `initial` | `initial/checkpoints/` |
| Development prediction | `teacher-predict` | `initial_predict/` |
| Geometric aggregation | `aggregate` | `aggregation/` |
| Fixed geometric teacher | `teacher` | `teacher_masks/`, `teacher_sdfs/` |
| Final training | `fullsdf` | `fullsdf/checkpoints/` |
| Test prediction | `predict` | `fullsdf_predict/` |
| Evaluation | `evaluate` | `evaluation/` |

All locations are relative to `run_root`. The `model_name` field names output and checkpoint subdirectories; it does not select the network architecture. Keep this field unchanged when using an existing run directory. A failed step stops subsequent steps. A complete run does not automatically skip existing results or resume training. After resolving a failure, select the required stage explicitly; existing-output protection remains in effect.

`train_python` is used for training, prediction, and evaluation. `geometry_python` is used for aggregation and teacher generation. A source installation automatically locates the geometry backend in the repository. For a wheel installation, install `segment3D` in the geometry environment or set `usegment_root` in the run configuration. The pipeline implementation is inside the Python package and does not depend on the repository's `scripts/` directory.

`configs/pipeline.yaml` is the main run configuration. `configs/betaseg/` and `configs/urocell/` contain reference copies of experiment parameters; initialization uses packaged templates. To change training parameters for a run, execute `--stage initialize`, edit the generated YAML files in the run directory, and execute subsequent stages individually. See [Other datasets](EXTENDING.md) for custom templates.

Individual `init`, `check`, `train`, `teacher`, `evaluate`, and `predict` commands remain available. `scripts/run_pipeline.py` and `scripts/aggregate_teacher.py` are compatibility wrappers around the same implementation. Data preparation scripts convert each dataset's original files to the shared input format.

Prediction within the complete workflow calls `sparse2geo predict` using generated per-volume configurations. Individual and pipeline predictions share the same data loader, model prediction step, and output writer. The configured image and label files determine the volumes and valid prediction regions. See [Usage](USAGE.md) for input requirements and [Method](METHOD.md) for the network and training objectives.

The training method is fixed. Run-directory YAML files specify the training phase, data configuration, and runtime parameters. Obsolete method switches are not silently accepted.
