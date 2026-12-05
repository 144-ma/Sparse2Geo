import argparse
import torch 
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from sparse2geo_stage1.models import LVAEModel
from sparse2geo_stage1.dataloaders.datamodules import EPSSegDataModule
from sparse2geo_stage1.config.train import ExperimentConfig
from dotenv import load_dotenv
import wandb

MONITOR_METRIC = "val_full/dice_score_mean"
MONITOR_MODE = "max"


def _configure_reproducibility(seed: int | None, deterministic: bool, phase_name: str) -> None:
    """Apply a consistent reproducibility setup for a training phase."""
    if seed is not None:
        print(f"Setting random seed to {seed} for {phase_name} training...")
        L.seed_everything(seed, workers=True)

    if deterministic:
        print(f"Enabling deterministic execution for {phase_name} training.")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _trainer_deterministic_flag(deterministic: bool):
    """
    Lightning supports deterministic='warn', which keeps deterministic behavior when possible
    without crashing on CUDA ops that don't provide a strict deterministic implementation.
    """
    return "warn" if deterministic else False


def train(exp_config: ExperimentConfig):
    """Train one pipeline phase from scratch using the fixed Stage-I method."""
    train_config, dataset_config, model_config = exp_config.get_configs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strategy = DDPStrategy(find_unused_parameters=True) if torch.cuda.device_count() > 1 else "auto"
    dm = EPSSegDataModule(cfg=dataset_config, train_cfg=train_config)
    default_seed = getattr(dataset_config, "seed", None)
    supervised_seed = train_config.supervised_seed if train_config.supervised_seed is not None else default_seed
    _configure_reproducibility(
        seed=supervised_seed,
        deterministic=train_config.deterministic,
        phase_name="supervised",
    )
    
    model = LVAEModel(model_cfg=model_config, train_cfg=train_config).to(device)
    
    # Dummy forward pass to initialize model parameters
    if torch.cuda.device_count() > 1:
        model.eval()
        with torch.no_grad():
            model(
                torch.zeros(
                    size=(1,) + (model_config.color_channels,) + tuple(model_config.img_shape),
                    device=model.device,
                ),
                validation_mode=False,
            )
        model.train()
    
    supervised_best_ckpt_path = exp_config.best_checkpoint_path(mode="supervised")
    supervised_modelcheckpoint = ModelCheckpoint(
        monitor=MONITOR_METRIC,
        dirpath=supervised_best_ckpt_path.parent,
        filename=supervised_best_ckpt_path.stem,
        mode=MONITOR_MODE,
        save_top_k=train_config.checkpoint_save_top_k,
        save_last=False,
    )
    
    if train_config.use_wandb:
        supervised_logger = WandbLogger(
            name=f"{exp_config.experiment_name}_supervised",
            project=exp_config.project_name,
            save_dir=exp_config.get_log_dir(),
        )
    else:
        supervised_logger = TensorBoardLogger(
            name=f"{exp_config.experiment_name}_supervised",
            save_dir=exp_config.get_log_dir(),
        )
    
    #### SUPERVISED MODE ####
    supervised_trainer = L.Trainer(
        devices="auto",
        strategy=strategy,
        logger=supervised_logger,
        max_epochs=train_config.max_epochs,
        callbacks=[
                    supervised_modelcheckpoint,
                    EarlyStopping(
                        monitor=MONITOR_METRIC,
                        patience=train_config.early_stopping_patience,
                        mode=MONITOR_MODE,
                        check_on_train_epoch_end=False, # Match the final validation-based stopping schedule 
                    )
                ],
        precision = "16-mixed" if train_config.amp else 32,
        gradient_clip_val=train_config.max_grad_norm, 
        log_every_n_steps=train_config.log_every_n_steps,
        deterministic=_trainer_deterministic_flag(train_config.deterministic),
        use_distributed_sampler=False, # We have our own distributed sampler
        accumulate_grad_batches=train_config.accumulate_grad_batches,
        )
    
    supervised_trainer.fit(model, datamodule=dm)
    
    print("Supervised training complete. Best model at:", supervised_modelcheckpoint.best_model_path)
    # Finish the wandb run to avoid next run to log into the same run
    if train_config.use_wandb:
        wandb.finish()

def main():
    # Allows to be run as: python -m sparse2geo_stage1.train --exp_config path/to/exp_config.yaml --env_file path/to/.env
    parser = argparse.ArgumentParser(description="Train Sparse2Geo model")
    parser.add_argument("--exp_config", type=str, required=True, help="Path to experiment configuration YAML file")
    parser.add_argument("--env_file", type=str, default=".env", help="Path to .env file with environment variables")

    args = parser.parse_args()
    print("Loading experiment config from:", args.exp_config)
    print("Loading environment variables from:", args.env_file)
    load_dotenv(args.env_file)
    exp_config = ExperimentConfig.from_yaml(args.exp_config)

    train(exp_config)

if __name__ == "__main__":
   main()
