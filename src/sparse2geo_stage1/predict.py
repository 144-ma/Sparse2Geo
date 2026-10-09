import argparse
import lightning as L
from sparse2geo_stage1.models import LVAEModel
from sparse2geo_stage1.dataloaders.datamodules import EPSSegDataModule
from sparse2geo_stage1.config.train import ExperimentConfig
from dotenv import load_dotenv
import torch 
from lightning.pytorch.callbacks import BasePredictionWriter
from pathlib import Path
import os
import numpy as np
import zarr
from sparse2geo_stage1.utils.outputs import zarr_to_tiff
from typing import Dict, Set, Tuple

class PredictionWriterCallback(BasePredictionWriter):
    """
        Callback to write prediction outputs to Zarr and TIFF files after prediction.
    """
    def __init__(self, exp_config: ExperimentConfig, ckpt_path: Path):
        super().__init__(write_interval="batch")
        self.ckpt_path = ckpt_path
        self.exp_config = exp_config
        _, dataset_config, _ = exp_config.get_configs()
        self.test_keys = dataset_config.test_keys
        self._writers: Dict[str, zarr.Array] = {} # Dict[test_key, zarr.Array], zarr writers for each test_key for the current rank
        self.out_dir = self.exp_config.outputs_dir / "predictions" / self.ckpt_path.stem
        os.makedirs(self.out_dir, exist_ok=True)
        
        # TODO: We could gain even more speed by tuning chunk sizes based rank batch sizes and volume sizes
        self.chunks = (64, 128, 128)  # Z, Y, X chunk size for zarr arrays
        
        # Zarr chunks written by this rank for each test_key
        self.rank_chunks: Dict[str, Set[Tuple[int, int, int]]] = {tk: set() for tk in self.test_keys} # Dict[test_key, Set[(cz, cy, cx)]]
        # Corresponding cache Zarr output paths for each rank and test_key
        self._get_rank_out_path = lambda rank, test_key: self.out_dir / f"rank_{rank}_{test_key}.zarr"
        # Final output Zarr paths for each test_key
        self.final_out_paths: Dict[str, Path] = {tk: self.out_dir / f"{tk}.zarr" for tk in self.test_keys} 
    
    def setup(self, trainer, pl_module, stage):
        # Called on each rank before prediction starts
        if stage != "predict":
            return
        
        # Get volume shapes from datamodule
        dm = trainer.datamodule
        pred_shapes = {tk: trainer.datamodule.data["test_images"][tk].shape for tk in dm.cfg.test_keys}  # Dict[test_key, (C, Z, Y, X)]
        
        rank = trainer.global_rank

        self.rank_paths: Dict[str, Path] = {} # Dict[test_key, Path]
        
        for test_key in self.test_keys:
             # Initialize zarr arrays for this rank and test_key
            self.rank_paths[test_key] = self._get_rank_out_path(rank, test_key)

            self._writers[test_key] = zarr.open(
                self.rank_paths[test_key],
                mode='w',
                shape=pred_shapes[test_key][-3:], # (Z,Y,X), ignores channels
                dtype=np.int8, # Support -1 label
                fill_value=-1,
                chunks=self.chunks,
            )

    def write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
        
        preds = prediction["preds"].cpu().numpy().astype(np.int8)  # (B,)
        coords = prediction["coords"].cpu().numpy().astype(np.intp)  # (B,3)
        test_keys = np.asarray(prediction["keys"]) # Tuple containing corresponding filenames for each prediction in the batch

        # A single batch may contain samples from different test volumes
        # Group predictions by test_key so we can write them in a single operation

        for tk in np.unique(test_keys):
            mask = test_keys == tk
            preds_k = preds[mask]
            coords_k = coords[mask]

            zi, yi, xi = coords_k.T  # (N,)

            # TODO: This could be optimized by writing every chunk at once, instead of every batch at a time
            self._writers[tk][zi, yi, xi] = preds_k
        
            # Track written chunks for merging later
            cz = zi // self.chunks[0]
            cy = yi // self.chunks[1]
            cx = xi // self.chunks[2]

            # This updates chunks without duplicates
            unique_chunks = np.unique(np.column_stack((cz, cy, cx)), axis=0)
            self.rank_chunks[tk].update(map(tuple, unique_chunks))

                
        
    def on_predict_end(self, trainer, pl_module):
        """
            Only on rank 0, merge the ranks outputs and write.
        """
        
        
        for tk in self.test_keys:
            # Save written chunks for this rank and test_key
            np.save(self.out_dir / f"rank_{trainer.global_rank}_chunks_{tk}.npy", 
                    np.array(list(self.rank_chunks[tk]), dtype=np.int32))
       
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # Wait for all ranks to finish writing
            torch.distributed.barrier()

        if trainer.is_global_zero:
            print("Merging rank outputs...")
            self.merge(trainer)
    
    def merge(self, trainer):
        """
            Merge all ranks zarr outputs into a final zarr array.
            Should be ran ONLY on rank 0 and after each rank has finished writing..
        """
        if not trainer.is_global_zero:
            return
        print("Merging Zarr ranks...")

        for tk in self.test_keys:
            
            rank0 = zarr.open(self._get_rank_out_path(0, tk), mode="r")
    
            final = zarr.open(
                self.final_out_paths[tk],
                mode="w",
                shape=rank0.shape,
                chunks=rank0.chunks,
                dtype=rank0.dtype,
                fill_value=-1,
            )
            final[:] = rank0[:]

            for rank in range(1, trainer.world_size):
                z = zarr.open(self._get_rank_out_path(rank, tk), mode="r")
                chunks = np.load(self.out_dir / f"rank_{rank}_chunks_{tk}.npy")

                for cz, cy, cx in chunks:
                    z0 = cz * self.chunks[0]
                    y0 = cy * self.chunks[1]
                    x0 = cx * self.chunks[2]

                    sel = (
                        slice(z0, z0 + self.chunks[0]),
                        slice(y0, y0 + self.chunks[1]),
                        slice(x0, x0 + self.chunks[2]),
                    )

                    data = z[sel]
                    if not np.any(data != -1):
                        continue

                    out = final[sel]
                    mask = data != -1
                    out[mask] = data[mask]
                    final[sel] = out
                
                 # Convert final zarr to tiff
            print(f"Converting {tk} Zarr to TIFF...")
            zarr_to_tiff(self.final_out_paths[tk])
            print(f"Saved final prediction TIFF to: {self.final_out_paths[tk].with_suffix('.tif')}")
       

def predict_volume(exp_config: ExperimentConfig, checkpoint, batch_size: int = None):
    """Predict configured volumes with one explicit checkpoint.

    The device policy, precision, data loader and prediction writer follow the
    final experiment path. Evaluation is handled by sparse2geo_stage1.evaluate.
    """
    train_config, dataset_config, model_config = exp_config.get_configs()
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        train_config.test_batch_size = batch_size
    ckpt_path = Path(checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    output_dir = exp_config.outputs_dir / "predictions" / ckpt_path.stem
    if output_dir.exists():
        raise FileExistsError(output_dir)

    dm = EPSSegDataModule(cfg=dataset_config, train_cfg=train_config)
    model = LVAEModel.load_from_checkpoint(str(ckpt_path), model_cfg=model_config,
                                         train_cfg=train_config, weights_only=False)
    model.eval()
    strategy = "ddp" if torch.cuda.device_count() > 1 else "auto"
    trainer = L.Trainer(devices="auto", accelerator="gpu",
                        precision="16-mixed" if train_config.amp else 32,
                        strategy=strategy,
                        callbacks=[PredictionWriterCallback(exp_config=exp_config, ckpt_path=ckpt_path)])
    trainer.predict(model=model, datamodule=dm, return_predictions=False)


def main():
    parser = argparse.ArgumentParser(description="Predict configured Sparse2Geo volumes")
    parser.add_argument("--exp_config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env_file", default=".env")
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()
    load_dotenv(args.env_file)
    predict_volume(ExperimentConfig.from_yaml(args.exp_config), args.checkpoint, args.batch_size)


if __name__ == "__main__":
    main()
