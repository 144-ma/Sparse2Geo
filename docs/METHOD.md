# Stage I method

## Model and training phases

The initial and final models share a hierarchical VAE encoder-decoder and a dense semantic head. The initial model is trained without SDF supervision. Its predictions on development volumes are aggregated in 3D for class 2 to provide fixed geometric supervision. The final model is initialized and trained independently, rather than continuing from the initial model's weights.

Training includes reconstruction, KL, contrastive, and sparse cross-entropy (CE) terms. The final model's SDF regression and boundary consistency losses have weights of **0.05 and 0.05**, respectively. Run configurations use `phase: initial` or `phase: fullsdf` to identify the training phase.

The semantic head outputs logits over the full patch, but CE against manual annotations uses only the central GT label. The final semantic output is the softmax of the dense semantic head's central logits. A separate probability head, `segmentation_head`, participates in KL/JS regularization without an additional central classification CE loss. Dense outputs do not imply dense CE supervision over the full GT patch.

## Geometric teacher and losses

The XY/XZ/YZ views are orthogonal reslices of the same initial prediction volume. Slices use 8-connected components, with minimum object sizes of 8 in 2D and 64 in 3D. Indirect aggregation uses `cellpose_skel`, smooth sigma=1, gradient decay=0.25, 250 iterations, and momenta=0.98.

SDF = EDT(mask) - EDT(not mask), positive inside the foreground and negative outside. Values are clipped to ±16 without division by 16. SDF regression uses Smooth-L1 and selects teacher-foreground anchors.

Boundary consistency is evaluated where GT is not ignored and |SDF|≤1. It uses sigmoid(SDF/T), with T=1, as the target for BCE-with-logits on the single semantic logit for class 2. This is not BCE on multiclass softmax probabilities. GT filters the valid domain; target values come from the teacher.

## Sampling and validation

Anchor filtering generates 7 neighbors within radius 5 to determine whether an anchor is retained. This process also affects random number consumption. These neighbors are not additional neighborhood training samples.

The training sampling anchor is at index 31 of a 64×64 patch, whereas dense CE and semantic prediction read index 32. SDF and full label crops are aligned with the same shape. Sampling anchors and actual CE locations follow this coordinate convention.

Checkpoint selection and early stopping monitor `val_full/dice_score_mean`. Up to 15 representative validation slices are selected per development volume, with an XY stride of 16. Across three volumes, this validation uses at most 45 representative slices per epoch, rather than evaluating complete volumes every epoch.

## Evaluation and prediction

Evaluation uses the dataset-specific spatial domain described in [Volume prediction](USAGE.md). BetaSeg includes all Z slices within that domain and excludes GT=-1 voxels. Geometric distances use voxel units by default. HD95 is the maximum of the two directional 95th percentiles; ASSD is weighted by the numbers of surface points in the two directions. Classes without valid surfaces return null with a reason. When both masks are empty, Dice is null for UroCell and 1 for BetaSeg.

Prediction requires an experiment configuration, model weights, and the configured image and label files. Labels determine valid prediction positions in the data loader; they are not semantic targets during model inference. The SDF branch remains part of the checkpoint structure, but prediction does not read an external teacher. u-Segment3D is used to construct geometric supervision before final-model training.

## Run configuration

Configurations specify class counts, target class, annotation budget, data paths and splits, batch size, training epochs, devices, and data loading parameters.

Run `sparse2geo run --config ... --stage initialize` in a new run directory to generate configurations for the initial and final phases. See [Pipeline](PIPELINE.md) for configuration files, command precedence, and output directories.
