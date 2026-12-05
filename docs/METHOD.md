# Stage I method

## Model and training phases

The initial and final models share a hierarchical VAE encoder-decoder and a dense semantic head. The initial model is trained without SDF supervision. Its predictions on development volumes are aggregated in 3D for class 2 to provide fixed geometric supervision. The final model is trained from scratch using this teacher.

Training includes reconstruction, KL, contrastive, and sparse cross-entropy (CE) terms. The final model's SDF regression and boundary consistency losses have weights of **0.05 and 0.05**, respectively. Run configurations use `phase: initial` or `phase: fullsdf` to identify the training phase.

For training and sparse patch validation, semantic CE uses the logits and manual label at the sampled anchor. The final semantic output is the softmax of the dense semantic head's central logits. A separate probability head, `segmentation_head`, is used for KL/JS regularization.

## Geometric teacher and losses

The XY/XZ/YZ views are orthogonal reslices of the same initial prediction volume. Slices use 8-connected components, with minimum object sizes of 8 in 2D and 64 in 3D. Indirect aggregation uses `cellpose_skel`, smooth sigma=1, gradient decay=0.25, 250 iterations, and momenta=0.98.

SDF = EDT(mask) - EDT(not mask), positive inside the foreground and negative outside. Values are clipped to ±16 without division by 16. SDF regression uses Smooth-L1 and selects teacher-foreground anchors.

Boundary consistency uses valid GT voxels with |SDF|≤1. It applies BCE-with-logits to the class 2 semantic logit, with sigmoid(SDF/T) from the teacher as the target and T=1.

## Sampling and validation

The sampler retains an anchor when it finds 7 valid neighbors within a radius of 5 pixels.

Checkpoint selection and early stopping monitor `val_full/dice_score_mean`. Up to 15 representative validation slices are selected per development volume, with an XY stride of 16. Across the three volumes, this gives up to 45 representative slices per epoch.

## Evaluation and prediction

Evaluation uses the dataset-specific spatial domain described in [Volume prediction](STAGE1.md#volume-prediction). BetaSeg includes all Z slices within that domain and excludes GT=-1 voxels. Geometric distances use voxel units by default. HD95 is the maximum of the two directional 95th percentiles; ASSD is weighted by the numbers of surface points in the two directions. Classes without valid surfaces return null with a reason. When both masks are empty, Dice is null for UroCell and 1 for BetaSeg.

Prediction requires an experiment configuration, model weights, and the configured image and label files. Labels determine valid prediction positions in the data loader; they are not semantic targets during model inference. The SDF branch remains part of the checkpoint structure, but prediction does not read an external teacher. u-Segment3D is used to construct geometric supervision before final-model training.

## Run configuration

Configurations specify class counts, target class, annotation budget, data paths and splits, batch size, training epochs, devices, and data loading parameters.

Run `sparse2geo run --config ... --stage initialize` in a new run directory to generate configurations for the initial and final phases. See [Pipeline](PIPELINE.md) for configuration files, command precedence, and output directories.
