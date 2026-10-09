# Other datasets

Copy `configs/betaseg` to a new profile directory and edit both the initial and fullsdf configurations. Specify sample lists, class counts, split proportions, region parameters, and path templates explicitly; the generic configuration class does not supply BetaSeg defaults.

- `image_pattern` and `label_pattern` support `{key}` and `{split}`. The split is determined by train_keys/test_keys.
- Specify development and held-out test volumes, class counts, and per-class sampling budgets. The n_components value in `model.yaml` must match.
- Set teacher_dense_class_id. The suitability of a class for aggregation requires experimental assessment; class 2 does not denote the same organelle across datasets.
- Set prediction_padding to valid or reflect and define the evaluation domain accordingly.
- Keep phase set to initial and fullsdf for the respective configurations. Geometric supervision is determined by the phase, without a separate switch.

```bash
python -m sparse2geo_stage1 init --profile my_dataset --config-root /path/to/configs \
  --data-root /data/my_dataset --run-root /work/my_dataset_run
```

The initialization, training, teacher, prediction, and evaluation commands support custom profiles. The unified `run` command currently provides presets for the two built-in datasets. Use the same sequence of individual commands for new datasets. Supported inputs are single-channel volumes with 64×64 2D patches. Other input formats require changes and validation of the model and data loader, rather than a YAML change alone.

Run `check` and a small-volume test before full training. Preserve valid supervision locations, split indices, data hashes, seeds, and environment information. Do not use test volumes to select teacher parameters.
