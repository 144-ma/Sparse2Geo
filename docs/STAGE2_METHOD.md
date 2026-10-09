# Stage II method

## Regions and inputs

The sampling unit is a fixed-size local 3D region, rather than a connected component or biological instance. Its source class is the Stage I predicted class at the region center. Raw images and prediction volumes must share the same Z, Y, X geometry.

BetaSeg filters and samples candidates from the current predictions within configured Z-axis segments. For UroCell development data, candidate capacity determines the spatial training/validation split and quotas; the test volume is sampled separately. Volume-level development/test membership remains defined by configuration. Region centers are outputs of dataset construction for the current predictions.

For each input region, form the binary mask M of the class predicted at its center and compute `EDT(M) - EDT(~M)`, positive inside the mask and negative outside. Distances are computed within the input crop, clipped, and saved as float32. At loading time, divide by the clipping distance to obtain inputs in [-1,1]. Computing an SDF over the full volume and cropping it afterward is not equivalent.

Normalize Raw independently within each region to [0,1] using its 1st and 99th percentiles. If the percentiles coincide, fall back to the regional minimum and maximum; constant regions become zero. Input channels are ordered as Raw, local SDF. If crop dimensions differ from the network input shape, use trilinear interpolation with `align_corners=False`.

## Supervision target

Compute class-conditional semantic Dice within a fixed central core: `q = 2|P ∩ G| / (|P| + |G|)`, where P and G are the prediction and GT masks for the source class.

For BetaSeg, ignore voxels with GT=-1 and compute overlap over known GT voxels. A target is valid only if the known-GT fraction is at least 0.5 and the Dice denominator is positive. Prediction=-1 is false in the source-class mask and does not count as a prediction of that class. UroCell uses fully labeled 0/1/2/3 GT; a zero Dice denominator raises an error.

Only core Dice is used as the training target. Full-region Dice is recorded but does not replace the supervision target. GT is neither an input channel nor a source for candidate selection. The `test` command completes quality prediction before reading test GT to construct targets and evaluate.

## Network

RegionQualityCNN is a four-stage 3D CNN with 16, 32, 64, and 128 channels. Each stage contains two repetitions of `3×3×3 Conv3d(bias=False) → GroupNorm(8 groups) → ReLU`. The first three stages are followed by `MaxPool3d(2)`; the fourth is followed by global adaptive average pooling. The regression head is Dropout(0.25), Linear(128,64), ReLU, and Linear(64,1), followed by a sigmoid quality output.

ClassID is not passed to the regression head. It is used only for class-mask construction and grouped evaluation.

## Training

Training data are preloaded with batch size 8, seed 42, and `num_workers=0`. Sort the data by `split`, `source_class_id`, `volume_id`, and `stage2_id` before constructing the Dataset, then shuffle training samples with the DataLoader. Augmentation independently flips each spatial axis with probability 0.5. With probability 0.8, apply intensity scaling in [0.9,1.1] and an offset in [-0.05,0.05] to Raw, then clip to [0,1]. Intensity augmentation is not applied to SDFs.

The loss is Smooth-L1 with beta=0.05. AdamW uses a learning rate and weight decay of 1e-4. ReduceLROnPlateau monitors validation Macro MAE with factor=0.5 and patience=5. Train for at most 80 epochs. Update the best checkpoint when validation Macro MAE improves by more than 1e-6, and stop after 15 consecutive epochs without such an improvement.

The validation set is used for learning-rate scheduling, best-checkpoint selection, and early stopping.

## Evaluation

Compute overall MAE, RMSE, and Spearman correlation separately from macro metrics, which average equally across the three classes. Low quality is defined by the strict threshold `<0.90`, and severe low quality by `<0.80`. The risk score is `1-qhat`. Review@10% uses a ceiling operation for the review count and stable sorting. Undefined AUC or correlation values caused by single-class or constant inputs are represented as null.

The UroCell experiment assesses scale adaptation after updating the Stage I prediction source. Its experimental history includes prior access to test results from an earlier prediction source.
