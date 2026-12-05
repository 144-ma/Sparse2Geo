import lightning as L
from sparse2geo_stage1.modules.lvae import LadderVAE
from sparse2geo_stage1.config import LVAEConfig
from sparse2geo_stage1.config.train import TrainConfig
import torch 
import torch.nn.functional as F
from torchmetrics.classification import F1Score


class LVAEModel(L.LightningModule):
    def __init__(self, model_cfg: LVAEConfig, train_cfg: TrainConfig = None):
        super().__init__()
        self.cfg = model_cfg
        self.train_cfg = train_cfg
        self.model: LadderVAE = LadderVAE(model_cfg)

        # Placeholders for data statistics
        self.model.register_buffer("data_mean", torch.tensor(0.0))
        self.model.register_buffer("data_std", torch.tensor(0.0))        
        self.register_buffer("seen_samples", torch.zeros(1, dtype=torch.long))

        self.save_hyperparameters({"model_config": model_cfg.model_dump(), 
                                   "train_config": train_cfg.model_dump() if train_cfg else None})
        
        # DiceScore implemented as F1Score.
        # Index -1 is passed during selfsupervised mode for inpainting loss on unlabeled regions.
        # The full-validation loader is sharded across DDP ranks, so that metric
        # must synchronize states on compute to recover the exact global Dice.
        self.train_dice_score = F1Score(num_classes=self.cfg.n_components, average=None, task="multiclass", ignore_index=-1, sync_on_compute=False, dist_sync_on_step=True) 
        self.validation_dice_score = F1Score(num_classes=self.cfg.n_components, average=None, task="multiclass", ignore_index=-1, sync_on_compute=False, dist_sync_on_step=True)
        self.validation_full_dice_score = F1Score(num_classes=self.cfg.n_components, average=None, task="multiclass", ignore_index=-1, sync_on_compute=True, dist_sync_on_step=True)
        self.test_dice_score = F1Score(num_classes=self.cfg.n_components, average=None, task="multiclass", ignore_index=-1, sync_on_compute=False, dist_sync_on_step=True)
        self.current_true_epoch = 0

    def forward(self, x, y=None, validation_mode: bool = False):
        """
            Forward pass through the LVAE model.

            Args:
                inputs (torch.Tensor): Input tensor.
                labels (torch.Tensor, optional): Labels tensor. Defaults to None.
                validation_mode (bool, optional): Whether we are in validation mode 
                                                  (used to distinguish between validation and prediction). 
                                                  Controls whether to mask input or not and compute losses.
                                                  Defaults to False.
        """
        if torch.isnan(x).any() or torch.isinf(x).any():
            print("x has nan or inf")
        
        return self.model(x, y=y, validation_mode=validation_mode)

    def on_fit_start(self):
        # Add data statistics to the model before training or prediction (so that they are saved in checkpoints)
        # TODO: Fix this with a better method
        if self.model.data_std.sum() == 0:
            print("Data Statistics not found. Retrieving from datamodule...")
            mean, std = self.trainer.datamodule.get_data_statistics()
            self.model.data_mean = torch.as_tensor(mean, device=self.device)
            self.model.data_std = torch.as_tensor(std, device=self.device)
        else:
            print("Using existing data statistics from checkpoint.")
        print("Seen samples:", self.seen_samples.item())

    def training_step(self, batch, batch_idx):
        x, y, z, _, teacher_targets, _teacher_dense_mask, teacher_dense_sdf = self._unpack_train_batch(batch)
        batch_size = x.shape[0]

        outputs = self.model(x, y, validation_mode=False)

        inpainting_loss = outputs["inpainting_loss"]
        kld_loss = outputs["kl"]
        contrastive_loss = outputs["cl"]
        dense_patch_loss = self._compute_dense_patch_loss(outputs.get("dense_seg_logits"), z, y)
        main_cross_entropy_loss = dense_patch_loss
        teacher_dense_sdf_loss = self._compute_teacher_dense_sdf_loss(
            outputs.get("dense_sdf"),
            teacher_dense_sdf,
            teacher_targets,
        )
        teacher_sdf_seg_consistency_loss = self._compute_teacher_sdf_seg_consistency_loss(
            outputs.get("dense_seg_logits"),
            teacher_dense_sdf,
            z,
        )

        total_loss = (
            self.train_cfg.alpha * inpainting_loss +
            self.train_cfg.beta * kld_loss +
            self.train_cfg.gamma * contrastive_loss +
            self.train_cfg.dense_patch_loss_weight * main_cross_entropy_loss +
            self.train_cfg.teacher_sdf_loss_weight * teacher_dense_sdf_loss +
            self.train_cfg.teacher_sdf_seg_consistency_weight * teacher_sdf_seg_consistency_loss
        )

        self.seen_samples += batch_size * self.trainer.world_size

        self.log("train/IP", inpainting_loss * self.train_cfg.alpha, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/IP_unweighted", inpainting_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/KL", kld_loss * self.train_cfg.beta, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/KL_unweighted", kld_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/CL", contrastive_loss * self.train_cfg.gamma, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/CL_unweighted", contrastive_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/CE", main_cross_entropy_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/dense_patch_CE", dense_patch_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/teacher_dense_sdf_loss", teacher_dense_sdf_loss * self.train_cfg.teacher_sdf_loss_weight, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/teacher_dense_sdf_loss_unweighted", teacher_dense_sdf_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/teacher_sdf_seg_consistency_loss", teacher_sdf_seg_consistency_loss * self.train_cfg.teacher_sdf_seg_consistency_weight, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/teacher_sdf_seg_consistency_loss_unweighted", teacher_sdf_seg_consistency_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("train/total_loss", total_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("seen_samples", self.seen_samples, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, reduce_fx="max")
        
        self.current_true_epoch = self.trainer.train_dataloader.batch_sampler.current_true_epoch
        self.log("true_epoch", self.current_true_epoch, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True, reduce_fx="max")
        outputs["loss"] = total_loss
        preds = self._get_prediction_labels(outputs)
        self.train_dice_score.update(preds, y)

        return outputs

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        if dataloader_idx == 1:
            return self._full_validation_step(batch, batch_idx)

        x, y, z, _, teacher_targets, _teacher_dense_mask, teacher_dense_sdf = self._unpack_train_batch(batch)

        outputs = self.forward(x, 
                             y, 
                             validation_mode=True,
                             )

        inpainting_loss = outputs["inpainting_loss"]
        kld_loss = outputs["kl"]
        dense_patch_loss = self._compute_dense_patch_loss(outputs.get("dense_seg_logits"), z, y)
        main_cross_entropy_loss = dense_patch_loss
        contrastive_loss = (
            outputs["cl"] if not torch.isnan(outputs["cl"]) else torch.tensor(0.0, device=self.device)
        )
        teacher_dense_sdf_loss = self._compute_teacher_dense_sdf_loss(
            outputs.get("dense_sdf"),
            teacher_dense_sdf,
            teacher_targets,
        )
        teacher_sdf_seg_consistency_loss = self._compute_teacher_sdf_seg_consistency_loss(
            outputs.get("dense_seg_logits"),
            teacher_dense_sdf,
            z,
        )

        total_loss = (
            self.train_cfg.alpha * inpainting_loss +
            self.train_cfg.beta * kld_loss +
            self.train_cfg.gamma * contrastive_loss +
            self.train_cfg.dense_patch_loss_weight * main_cross_entropy_loss +
            self.train_cfg.teacher_sdf_loss_weight * teacher_dense_sdf_loss +
            self.train_cfg.teacher_sdf_seg_consistency_weight * teacher_sdf_seg_consistency_loss
        )

        self.log("val/IP", inpainting_loss * self.train_cfg.alpha, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/IP_unweighted", inpainting_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/KL", kld_loss * self.train_cfg.beta, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/KL_unweighted", kld_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/CL", contrastive_loss * self.train_cfg.gamma, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/CL_unweighted", contrastive_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/CE", main_cross_entropy_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/dense_patch_CE", dense_patch_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/teacher_dense_sdf_loss", teacher_dense_sdf_loss * self.train_cfg.teacher_sdf_loss_weight, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/teacher_dense_sdf_loss_unweighted", teacher_dense_sdf_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/teacher_sdf_seg_consistency_loss", teacher_sdf_seg_consistency_loss * self.train_cfg.teacher_sdf_seg_consistency_weight, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/teacher_sdf_seg_consistency_loss_unweighted", teacher_sdf_seg_consistency_loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/total_loss", total_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("seen_samples", self.seen_samples, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, reduce_fx="max")
        self.log("true_epoch", self.current_true_epoch, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True, reduce_fx="max")

        outputs["loss"] = total_loss
        preds = self._get_prediction_labels(outputs)
        self.validation_dice_score.update(preds, y)

        return outputs

    def _full_validation_step(self, batch, batch_idx):
        x, y, _, coords, key = self._unpack_prediction_batch(batch)
        outputs = self.forward(
            x,
            y=None,
            validation_mode=False,
        )
        preds = self._get_prediction_labels(outputs)[:, None]
        self.validation_full_dice_score.update(preds.to(y.device), y)
        return {
            "preds": preds,
            "labels": y,
            "coords": coords,
            "keys": key,
        }

    def on_test_epoch_start(self):
        super().on_test_epoch_start()
        self.test_dice_score.reset()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, y, s, c, key = self._unpack_prediction_batch(batch)
        x = (x - self.model.data_mean) / self.model.data_std
        outputs = self.forward(x, 
                             y=None, 
                             validation_mode=False,
                                              )
        outputs["class_probabilities"] = self._get_prediction_probabilities(outputs)
        outputs["preds"] = self._get_prediction_labels(outputs)[:, None]  # Add channel dim for compatibility
        outputs["labels"] = y
        outputs["coords"] = c
        outputs["keys"] = key
        self.test_dice_score.update(outputs["preds"].to(y.device), y)
        return outputs

    def on_test_epoch_end(self):
        if self.trainer.is_global_zero:
            # We are node 0 device 0
            dice_loss_per_class = self.test_dice_score.compute()
            for class_idx, dice_score in enumerate(dice_loss_per_class):
                self.log(f'test/dice_score_class_{class_idx}', dice_score, prog_bar=True, sync_dist=False)
            self.log('test/dice_score_mean', dice_loss_per_class.mean(), prog_bar=True, sync_dist=False)
            self.test_dice_score.reset()
        super().on_test_epoch_end()

    def predict_step(self, batch, batch_idx, dataloader_idx=0, normalize=True):
        x, labels, _, coords, key = self._unpack_prediction_batch(batch)
        if normalize:
            x = (x - self.model.data_mean) / self.model.data_std
        outputs = self.forward(x, y=None, validation_mode=False)
        outputs["class_probabilities"] = self._get_prediction_probabilities(outputs)
        preds = self._get_prediction_labels(outputs)[:, None]  # Add channel dim for compatibility
        outputs["labels"] = labels
        outputs["coords"] = coords
        outputs["preds"] = preds
        outputs["keys"] = key
        return outputs

    def on_train_epoch_end(self):
        dice_loss_per_class = self.train_dice_score.compute()
        for class_idx, dice_score in enumerate(dice_loss_per_class):
            self.log(f'train/dice_score_class_{class_idx}', dice_score, prog_bar=True, sync_dist=True)
        self.log('train/dice_score_mean', dice_loss_per_class.mean(), prog_bar=True, sync_dist=True)
        self.train_dice_score.reset()

    def on_validation_epoch_end(self):
        dice_loss_per_class = self.validation_dice_score.compute()
        for class_idx, dice_score in enumerate(dice_loss_per_class):
            self.log(f'val/dice_score_class_{class_idx}', dice_score, prog_bar=True, sync_dist=True)
        self.log('val/dice_score_mean', dice_loss_per_class.mean(), prog_bar=True, sync_dist=True)
        self.validation_dice_score.reset()

        full_dice_per_class = self.validation_full_dice_score.compute()
        for class_idx, dice_score in enumerate(full_dice_per_class):
            self.log(f'val_full/dice_score_class_{class_idx}', dice_score, prog_bar=False, sync_dist=True)
        self.log('val_full/dice_score_mean', full_dice_per_class.mean(), prog_bar=True, sync_dist=True)
        self.validation_full_dice_score.reset()


    def configure_optimizers(self):
        optimizer = torch.optim.Adamax(self.model.parameters(),
                                       lr=self.train_cfg.lr, 
                                       weight_decay=self.train_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, "min", patience=self.train_cfg.lr_patience, factor=self.train_cfg.lr_factor, min_lr=self.train_cfg.lr_min
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/total_loss_epoch/dataloader_idx_0",
            },
        }



    def configure_callbacks(self):
        return super().configure_callbacks()


    def _unpack_train_batch(self, batch):
        if len(batch) != 7:
            raise ValueError("Expected the seven-field sparse/teacher anchor batch")
        return batch

    def _unpack_prediction_batch(self, batch):
        return batch

    def _compute_dense_patch_loss(self, dense_seg_logits, segment_targets, center_labels):
        if dense_seg_logits is None or segment_targets is None:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)

        targets = segment_targets.to(dense_seg_logits.device).long()
        if targets.dim() == dense_seg_logits.dim():
            targets = targets.squeeze(1)

        if center_labels is not None:
            center_labels = center_labels.view(-1).long().to(dense_seg_logits.device)
            valid_mask = center_labels != -1
            if not torch.any(valid_mask):
                return torch.tensor(0.0, dtype=torch.float32, device=dense_seg_logits.device)
            dense_seg_logits = dense_seg_logits[valid_mask]
            targets = targets[valid_mask]

        # SparsePatchDataset places the sampled anchor at the lower central index.
        sparse_targets = torch.full_like(targets, fill_value=-1)
        anchor = tuple((size - 1) // 2 for size in targets.shape[1:])
        index = (slice(None), *anchor)
        sparse_targets[index] = targets[index]
        targets = sparse_targets

        if not torch.any(targets != -1):
            return torch.tensor(0.0, dtype=torch.float32, device=dense_seg_logits.device)

        return F.cross_entropy(dense_seg_logits, targets, ignore_index=-1)

    def _extract_center_logits(self, dense_seg_logits):
        if dense_seg_logits is None:
            return None

        spatial_shape = dense_seg_logits.shape[2:]
        center_idx = tuple(size // 2 for size in spatial_shape)
        index = (slice(None), slice(None), *center_idx)
        return dense_seg_logits[index]

    def _get_prediction_probabilities(self, outputs):
        center_logits = self._extract_center_logits(outputs["dense_seg_logits"])
        return F.softmax(center_logits, dim=1)

    def _get_prediction_labels(self, outputs):
        probs = self._get_prediction_probabilities(outputs)
        return torch.argmax(probs, dim=-1)

    def _compute_teacher_dense_sdf_loss(self, dense_sdf_pred, teacher_dense_sdf, teacher_targets):
        if not self.train_cfg.geometry_enabled or dense_sdf_pred is None or teacher_dense_sdf is None:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)

        teacher_dense_sdf = teacher_dense_sdf.to(dense_sdf_pred.device).float()

        if teacher_targets is not None:
            teacher_targets = teacher_targets.view(-1).long().to(dense_sdf_pred.device)
            valid_mask = teacher_targets == self.train_cfg.teacher_dense_class_id
        else:
            valid_mask = torch.ones(dense_sdf_pred.shape[0], dtype=torch.bool, device=dense_sdf_pred.device)

        if not torch.any(valid_mask):
            return torch.tensor(0.0, dtype=torch.float32, device=dense_sdf_pred.device)

        preds = dense_sdf_pred[valid_mask]
        targets = teacher_dense_sdf[valid_mask]
        return F.smooth_l1_loss(preds, targets, reduction="mean")

    def _compute_teacher_sdf_seg_consistency_loss(self, dense_seg_logits, teacher_dense_sdf, segment_targets):
        if (
            not self.train_cfg.geometry_enabled
            or dense_seg_logits is None
            or teacher_dense_sdf is None
            or segment_targets is None
        ):
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)

        class_id = int(self.train_cfg.teacher_dense_class_id)
        if class_id < 0 or class_id >= dense_seg_logits.shape[1]:
            raise ValueError(f"teacher_dense_class_id {class_id} is out of range for dense_seg_logits with {dense_seg_logits.shape[1]} channels.")

        teacher_dense_sdf = teacher_dense_sdf.to(dense_seg_logits.device).float()
        segment_targets = segment_targets.to(dense_seg_logits.device).long()
        if segment_targets.dim() == dense_seg_logits.dim():
            segment_targets = segment_targets.squeeze(1)

        class_logits = dense_seg_logits[:, class_id : class_id + 1]
        targets = segment_targets.unsqueeze(1)
        valid_mask = targets != -1

        boundary_width = self.train_cfg.teacher_sdf_seg_consistency_boundary_width
        valid_mask = valid_mask & (teacher_dense_sdf.abs() <= float(boundary_width))

        if not torch.any(valid_mask):
            return torch.tensor(0.0, dtype=torch.float32, device=dense_seg_logits.device)

        temp = max(float(self.train_cfg.teacher_sdf_seg_consistency_temperature), 1e-6)
        # Positive SDF means inside the teacher foreground region.
        soft_target = torch.sigmoid(teacher_dense_sdf / temp)
        loss_map = F.binary_cross_entropy_with_logits(
            class_logits,
            soft_target,
            reduction="none",
        )

        return loss_map[valid_mask].mean()
