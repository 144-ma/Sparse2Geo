# Stage I pipeline reference

`sparse2geo run --config configs/pipeline.yaml` runs the stages below in order. Add `--stage` followed by a stage name to run a single step. All outputs are relative to `run_root`.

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

Paths in the pipeline YAML are relative to that file. Command-line arguments override the corresponding YAML values, and paths supplied on the command line are relative to the working directory. Set `train_python` for training, prediction, and evaluation, and `geometry_python` for aggregation and teacher construction. Source installations use the bundled geometry backend. With a wheel installation, install `segment3D` in the geometry environment or set `usegment_root`.

Initialization uses the packaged templates and writes editable YAMLs under `run_root`. To customize a run, start with `--stage initialize`, edit the generated files, and run the remaining stages individually. The `model_name` field determines the model's checkpoint and output directory names.

To check the configured inputs after initialization, run the first command below. After constructing the teacher, use the second command to check its masks and SDFs before final training.

```bash
sparse2geo check --experiment /work/sparse2geo/betaseg_seed42/initial/exp_config.yaml --data --include-test
sparse2geo check --experiment /work/sparse2geo/betaseg_seed42/fullsdf/exp_config.yaml --data
```

For installation and single-volume prediction, see the [Stage I usage guide](STAGE1.md).
