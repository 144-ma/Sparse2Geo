from typing import Optional, Union, Literal, ClassVar
from pydantic import Field, ConfigDict
from sparse2geo_stage1.config.base import BaseEPSConfig
from sparse2geo_stage1.config.datasets import BaseEPSDatasetConfig
from sparse2geo_stage1.config.models import BaseEPSModelConfig, LVAEConfig
from pathlib import Path


class TrainConfig(BaseEPSConfig):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    phase: Literal["initial", "fullsdf"] = Field(default="initial", description="Pipeline training phase")
    # Fixed method constants, deliberately absent from the user configuration.
    dense_patch_loss_weight: ClassVar[float] = 1.0
    teacher_sdf_loss_weight: ClassVar[float] = 0.05
    teacher_sdf_seg_consistency_weight: ClassVar[float] = 0.05
    teacher_sdf_seg_consistency_temperature: ClassVar[float] = 1.0
    teacher_sdf_seg_consistency_boundary_width: ClassVar[float] = 1.0

    @property
    def geometry_enabled(self) -> bool:
        return self.phase == "fullsdf"

    model_name: str = Field(default="eps_seg_default", description="Name of the model")
    supervised_seed: Union[int, None] = Field(default=None, description="Random seed for supervised training. Does not affect data shuffling if a dataset seed is provided. See config.dataset.")
    deterministic: bool = Field(default=False, description="Whether to use deterministic training (may slow down training but ensures reproducibility)")
    lr: float = Field(default=3e-5, description="Learning rate")
    lr_patience: int = Field(default=10, description="Patience for learning rate scheduler")
    lr_factor: float = Field(default=0.9, description="Factor for learning rate scheduler")
    lr_min: float = Field(default=1e-12, description="Minimum learning rate")
    weight_decay: float = Field(default=0.0, description="Weight decay for optimizer")
    max_epochs: int = Field(default=1000, description="Maximum number of training (pseudo) epochs")
    early_stopping_patience: int = Field(default=150, description="Patience for early stopping")
    checkpoint_save_top_k: int = Field(default=1, description="Number of top checkpoints to keep for the monitored validation metric.")
    batch_size: int = Field(default=128, description="Batch size for training")
    batches_per_pseudoepoch: Union[int, None] = Field(default=100, description="Number of batches per pseudo-epoch. If None, it is set to dataset_size / batch_size. Must be divisible by num_gpus.")
    test_batch_size: int = Field(default=512, description="Batch size for testing/inference")
    num_workers: int = Field(default=8, description="Number of DataLoader worker processes for validation/testing/prediction.")
    pin_memory: bool = Field(default=True, description="Use pinned memory in DataLoader for faster host-to-device transfer.")
    prefetch_factor: int = Field(default=4, description="Number of batches loaded in advance by each worker.")
    amp: bool = Field(default=True, description="Use mixed precision training")
    max_grad_norm: Optional[float] = Field(default=1.0, description="Maximum gradient norm")
    alpha: float = Field(default=1.0, description="Weight for the inpainting loss")
    beta: float = Field(default=1e-2, description="Weight for the KLD loss")
    gamma: float = Field(default=0.1, description="Weight for the contrastive loss")
    use_wandb: bool = Field(default=True, description="Use Weights and Biases for logging (if key is set in .env file)")
    log_every_n_steps: int = Field(default=1, description="Logging frequency in steps")
    accumulate_grad_batches: int = Field(default=1, description="Number of batches to accumulate gradients over before performing an optimizer step. Useful for simulating larger batch sizes with limited GPU memory.")

    teacher_patches_per_batch: int = Field(default=16, description="Number of teacher-guided anchor patches to include in each training batch.")
    teacher_samples_per_slice: int = Field(default=1, description="Maximum number of teacher-guided centers sampled per z slice.")


    teacher_dense_class_id: int = Field(default=2, description="Class id used for dense teacher supervision.")



class ExperimentConfig(BaseEPSConfig):
    project_name: str = Field(default="eps-seg-default-project", description="Name of the project, e.g. used in WandB logging")
    train_cfg_path: str = Field(default=None, description="Path to the training configuration YAML file. Can be either absolute or relative to the experiment config file")
    dataset_cfg_path: str = Field(description="Path to the dataset configuration YAML file. Can be either absolute or relative to the experiment config file")
    model_cfg_path: str = Field(default=None, description="Path to the model configuration YAML file. Can be either absolute or relative to the experiment config file")

    def get_configs(self) -> tuple[TrainConfig, BaseEPSDatasetConfig, BaseEPSConfig]:
        """Load and return the training, dataset, and model configurations objects from the provided paths."""

        # Paths can be either absolute or relative to the experiment config file

        if self.train_cfg_path:
            train_cfg_path = Path(self.train_cfg_path)
            if not train_cfg_path.is_absolute():
                train_cfg_path = Path(self.config_yaml_path).parent / train_cfg_path

            train_cfg = TrainConfig.from_yaml(train_cfg_path)
            print(f"Loaded training config from {train_cfg_path}")
        else:
            train_cfg = TrainConfig()
            print("Using default training config")


        dataset_cfg_path = Path(self.dataset_cfg_path)
        if not dataset_cfg_path.is_absolute():
            dataset_cfg_path = Path(self.config_yaml_path).parent / dataset_cfg_path
        dataset_cfg = BaseEPSDatasetConfig.from_yaml(dataset_cfg_path)

        if self.model_cfg_path:
            model_cfg_path = Path(self.model_cfg_path)
            if not model_cfg_path.is_absolute():
                model_cfg_path = Path(self.config_yaml_path).parent / model_cfg_path
            model_cfg = BaseEPSModelConfig.from_yaml(model_cfg_path)
            print(f"Loaded model config from {model_cfg_path}")
        else:
            model_cfg = LVAEConfig()
            print("Using default LVAE config")

        return train_cfg, dataset_cfg, model_cfg

    @property
    def experiment_root(self) -> Path:
        """Return the root directory of the experiment based on the config YAML path."""
        if self.config_yaml_path is None:
            raise ValueError("config_yaml_path is not set.")
        return Path(self.config_yaml_path).parent
    
    @property
    def experiment_name(self) -> str:
        """Return the name of the experiment based on the config YAML file name."""
        if self.config_yaml_path is None:
            raise ValueError("config_yaml_path is not set.")
        return Path(self.config_yaml_path).stem
    
    @property
    def checkpoints_dir(self) -> Path:
        """Return the directory path for saving checkpoints."""
        return self.experiment_root / "checkpoints"
    
    @property
    def outputs_dir(self) -> Path:
        """Return the directory path for saving outputs."""
        train_cfg, dataset_cfg, model_cfg = self.get_configs()
        return self.experiment_root / "outputs" / self.experiment_name / train_cfg.model_name 
    
    @property
    def results_csv_path(self) -> Path:
        """Return the directory path for saving results."""
        train_cfg, dataset_cfg, model_cfg = self.get_configs()
        return self.experiment_root / "results" / self.experiment_name / train_cfg.model_name / "results.csv"

    @property
    def logs_dir(self) -> Path:
        """Return the directory path for saving logs."""
        return self.experiment_root / "logs"

    def best_checkpoint_path(self, mode: Literal["supervised"] = "supervised") -> Path:
        """Return the path to the best model checkpoint based on the training mode."""
        if mode != "supervised":
            raise ValueError("Only the fixed Stage-I training path is supported")
        train_cfg, dataset_cfg, model_cfg = self.get_configs()

        return self.checkpoints_dir.resolve() / self.experiment_name / train_cfg.model_name / f"best_{mode}.ckpt"
    
    def get_log_dir(self) -> Path:
        """Return the directory path for saving logs."""
        train_cfg, dataset_cfg, model_cfg = self.get_configs()

        return self.logs_dir.resolve() / self.experiment_name / train_cfg.model_name
