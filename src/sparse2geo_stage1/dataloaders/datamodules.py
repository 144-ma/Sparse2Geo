import lightning as L
from tqdm import tqdm
from sparse2geo_stage1.config.datasets import BaseEPSDatasetConfig
from pathlib import Path
import tifffile as tiff
import numpy as np
from typing import Dict, Tuple, Union
from sparse2geo_stage1.dataloaders.datasets import SparsePatchDataset, PredictionDataset
from sparse2geo_stage1.dataloaders.prediction import ReflectPredictionDataset
from sparse2geo_stage1.config.train import TrainConfig
from torch.utils.data import DataLoader, Subset
import torch.distributed as dist
from sparse2geo_stage1.dataloaders.samplers import BalancedAnchorBatchSampler, PseudoEpochDistributedParallelBatchSampler
from sparse2geo_stage1.dataloaders.utils import flex_collate
import yaml
from typing import Literal, List

class EPSSegDataModule(L.LightningDataModule):
    """ 
        Base class for EPS-Seg DataModules.
        Supports sparse anchor datasets with caching, normalization, and data splitting.

        To implement a new dataset, subclass this class and override:

            - prepare_data(): Cache data here if needed. Called on a single process, so do not assign state here.
            - _load_
    """

    def __init__(self, cfg: BaseEPSDatasetConfig, train_cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.train_cfg = train_cfg
        
        self.data = {}

        self.train_dataset = None
        self.val_dataset = None
        self.full_val_dataset = None
        self.test_dataset = None
        self.predict_dataset = None

         # Define cache paths
        self.cache_dirs = {
            "train_idx": Path(self.cfg.cache_dir) / "train_idx.npy",
            "val_idx": Path(self.cfg.cache_dir) / "val_idx.npy",
            "data_mean": Path(self.cfg.cache_dir) / "data_mean.npy",
            "data_std": Path(self.cfg.cache_dir) / "data_std.npy",    
        }
        for key in self.cfg.train_keys:
            self.cache_dirs[f"{key}_normalized"] = Path(self.cfg.cache_dir) / f"{key}_normalized.tif"
            self.cache_dirs[f"{key}_labels"] = Path(self.cfg.cache_dir) / f"{key}_labels.tif"

    def _load_teacher_masks(self, keys: List[str]) -> Dict[str, np.ndarray]:
        if not self.cfg.teacher_mask_dir:
            raise ValueError("teacher_mask_dir must be set when teacher supervision is enabled.")

        teacher_masks = {}
        teacher_class_id = self.train_cfg.teacher_dense_class_id
        for key in keys:
            teacher_path = Path(self.cfg.teacher_mask_dir) / key / f"{key}_class{teacher_class_id}_teacher_mask.tif"
            if not teacher_path.exists():
                raise FileNotFoundError(f"Teacher mask not found: {teacher_path}")
            teacher_masks[key] = tiff.imread(teacher_path).astype(np.uint8)
        return teacher_masks

    def _load_teacher_sdfs(self, keys: List[str]) -> Dict[str, np.ndarray]:
        if not self.cfg.teacher_sdf_dir:
            raise ValueError("teacher_sdf_dir must be set when teacher SDF is enabled.")

        teacher_sdfs = {}
        teacher_class_id = self.train_cfg.teacher_dense_class_id
        for key in keys:
            teacher_path = Path(self.cfg.teacher_sdf_dir) / key / f"{key}_class{teacher_class_id}_teacher_sdf.tif"
            if not teacher_path.exists():
                raise FileNotFoundError(f"Teacher SDF not found: {teacher_path}")
            teacher_sdfs[key] = tiff.imread(teacher_path).astype(np.float32)
        return teacher_sdfs

    def _check_cache_dir(self):
        """
            Ensure data_dir and cache_dir exist and has data in it.
        """
        for path in self.cache_dirs.values():
            if not path.exists():
                raise FileNotFoundError(f"Cache file {path} does not exist. Recaching required.")

    def prepare_data(self):
        """
            Prepare data for training, validation, testing, and prediction.
            In EPSSeg, this means caching dataset splits to a local folder that is accessible by all nodes.
            DO NOT assign any class state in this method.
        """
        if self.cfg.enable_cache:
            try:
                print(f"Checking cache directory at {self.cfg.cache_dir}...")
                self._check_cache_dir()
                print("Cache directory is valid. Skipping caching.")
            except Exception as e:
                print("Cache directory is invalid or incomplete. Loading original data and caching...")
                data_to_cache = self._load_original_dataset_split(split='trainval')
                self._cache_dataset_splits(data_to_cache)
                print("Caching complete.")
        else:
            print("Caching is disabled. Skipping caching step.")

    def get_data_statistics(self) -> Tuple[float, float]:
        """
            Returns the data mean and standard deviation.
            This function is called from the model during setup, to register the statistics as buffers.
            Mean and std are then used during inference for normalization.
        """
        return self.data["data_mean"], self.data["data_std"]
    
    def train_dataloader(self):
  
        train_sampler = BalancedAnchorBatchSampler(
                self.train_dataset,
                total_patches_per_batch=self.train_cfg.batch_size,
                shuffle=True,

                teacher_patches_per_batch=self.train_cfg.teacher_patches_per_batch if self.train_cfg.geometry_enabled else 0,
            )
        
        train_sampler = PseudoEpochDistributedParallelBatchSampler(
            self.train_dataset,
            sampler=train_sampler,
            shuffle=False, # The underlying sampler is already shuffled
            batches_per_pseudoepoch=self.train_cfg.batches_per_pseudoepoch,
        )

        kwargs = {
            "dataset": self.train_dataset,
            "batch_sampler": train_sampler,
            "collate_fn": flex_collate,
            "num_workers": self.train_cfg.num_workers,
            "pin_memory": self.train_cfg.pin_memory,
            "persistent_workers": self.train_cfg.num_workers > 0,
        }
        if self.train_cfg.num_workers > 0:
            kwargs["prefetch_factor"] = self.train_cfg.prefetch_factor

        return DataLoader(**kwargs)

    def _shard_full_eval_dataset(self, dataset):
        """
            Split expensive full-eval datasets across DDP ranks without duplicating
            samples. Lightning auto-distributed samplers are disabled globally in
            this project because train/patch-validation use custom samplers, so we
            shard the plain full-validation loader manually here.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return dataset

        world_size = dist.get_world_size()
        if world_size <= 1:
            return dataset

        rank = dist.get_rank()
        indices = list(range(rank, len(dataset), world_size))
        return Subset(dataset, indices)

    def val_dataloader(self):
        val_sampler = BalancedAnchorBatchSampler(
                self.val_dataset,
                total_patches_per_batch=self.train_cfg.batch_size,
                shuffle=False,

            )
        val_sampler = PseudoEpochDistributedParallelBatchSampler(
            self.val_dataset,
            sampler=val_sampler,
            shuffle=False,
        )

        patch_val_kwargs = {
            "dataset": self.val_dataset,
            "batch_sampler": val_sampler,
            "collate_fn": flex_collate,
            "num_workers": self.train_cfg.num_workers,
            "pin_memory": self.train_cfg.pin_memory,
            "persistent_workers": self.train_cfg.num_workers > 0,
        }
        if self.train_cfg.num_workers > 0:
            patch_val_kwargs["prefetch_factor"] = self.train_cfg.prefetch_factor

        patch_val_loader = DataLoader(**patch_val_kwargs)
        sharded_full_val_dataset = self._shard_full_eval_dataset(self.full_val_dataset)
        kwargs = {
            "dataset": sharded_full_val_dataset,
            "batch_size": self.train_cfg.test_batch_size,
            "shuffle": False,
            "num_workers": self.train_cfg.num_workers,
            "pin_memory": self.train_cfg.pin_memory,
            "persistent_workers": self.train_cfg.num_workers > 0,
        }
        if self.train_cfg.num_workers > 0:
            kwargs["prefetch_factor"] = self.train_cfg.prefetch_factor

        full_val_loader = DataLoader(**kwargs)

        return [patch_val_loader, full_val_loader]
    
    def test_dataloader(self):
        kwargs = {
            "dataset": self.test_dataset,
            "batch_size": self.train_cfg.test_batch_size,
            "shuffle": False,
            "num_workers": self.train_cfg.num_workers,
            "pin_memory": self.train_cfg.pin_memory,
            "persistent_workers": self.train_cfg.num_workers > 0,
        }
        if self.train_cfg.num_workers > 0:
            kwargs["prefetch_factor"] = self.train_cfg.prefetch_factor

        return DataLoader(
            **kwargs,
        )
    
    def predict_dataloader(self):
        kwargs = {
            "dataset": self.predict_dataset,
            "batch_size": self.train_cfg.test_batch_size,
            "shuffle": False,
            "num_workers": self.train_cfg.num_workers,
            "pin_memory": self.train_cfg.pin_memory,
            "persistent_workers": self.train_cfg.num_workers > 0,
        }
        if self.train_cfg.num_workers > 0:
            kwargs["prefetch_factor"] = self.train_cfg.prefetch_factor

        return DataLoader(
            **kwargs,
        )




    def _compute_statistics(
        self, images: Dict[str, np.ndarray], train_idx: Dict[str, np.ndarray]
    ):
        """
        Computes mean and standard deviation of the training data.

        Args:
            images (dict): Dictionary mapping keys to image arrays.
            train_idx (dict): Dictionary mapping keys to training indices.
        Returns:
            data_mean (float): Mean of the training data.
            data_std (float): Standard deviation of the training data.
        """
        all_elements = np.concatenate(
            [images[key][train_idx[key]].flatten() for key in self.cfg.train_keys]
        )
        data_mean = np.mean(all_elements)
        data_std = np.std(all_elements.astype(np.float32))
        return data_mean, data_std

    def _shuffle_and_split(
        self, labels: Dict[str, np.ndarray], shuffle=True
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Splits dataset into training and validation sets (85% - 15%).
        And shuffles the indices if specified.

        Args:
            labels (dict): Dictionary mapping keys (file names) to label arrays.
            shuffle (bool): Whether to shuffle the indices before splitting.
        Returns:
            train_idx (dict): Dictionary mapping keys (file names) to training indices.
            val_idx (dict): Dictionary mapping keys (file names) to validation indices.

        """
        # Function adapted from original boilerplate.dataloader script to preserve reproducible splits
        keys = self.cfg.train_keys
        train_idx, val_idx = {}, {}
        # WARNING: Here RandomState is used to ensure backward compatibility with paper results (that were generated with np.random.seed)
        # DO NOT CHANGE TO np.random.default_rng unless you are ok with having different dataset splits than in the paper
        rng = np.random.RandomState(self.cfg.seed)
        for key in keys:
            # valid indices are the indices of z-slices where labels are not all -1 (i.e., they are not outside the cell)
            valid_indices = np.where(~np.all(labels[key] == -1, axis=(1, 2)))[0]
            total_samples = valid_indices.shape[0]
            if shuffle:
                rng.shuffle(valid_indices)  # Shuffles in place

            # Compute split index
            split_idx = int(self.cfg.train_to_val_ratio * total_samples)

            # Split the indices
            train_idx[key] = valid_indices[:split_idx]
            val_idx[key] = valid_indices[split_idx:]
        return train_idx, val_idx
    
    def _normalize_data_inplace(
        self, images: Dict[str, np.ndarray], data_mean: float, data_std: float
    ) -> Dict[str, np.ndarray]:
        """
        Normalizes the images using the provided mean and standard deviation.
        This is done in-place.

        Args:
            images (dict): Dictionary mapping keys to image arrays.
            data_mean (float): Mean for normalization.
            data_std (float): Standard deviation for normalization.
        Returns:
            normalized_images (dict): Dictionary mapping keys to normalized image arrays.
        """
        for key in tqdm(self.cfg.train_keys, "Normalizing data"):
            images[key] = (images[key] - data_mean) / data_std
        return images
    
    def _load_original_img_lbls(self, keys: List[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
            Load the original images and labels from data_dir according to the folder structure defined in the dataset config.

            Args:
                keys (list): List of keys (file names without extensions) to load.
            Returns:
                images (dict): Dictionary mapping keys to image arrays.
                labels (dict): Dictionary mapping keys to label arrays.
        """
        img_lbl_paths = self.cfg.get_image_label_paths(keys)
        imgs = {}
        lbls = {}
        for key, (img_path, lbl_path) in img_lbl_paths.items():
            imgs[key] = tiff.imread(img_path).astype(np.float16)
            lbls[key] = tiff.imread(lbl_path).astype(np.float16)
        return imgs, lbls
    
    def setup(self, stage):
        """
            Setup the DataModule for different stages: 'fit', 'validate', 'test', 'predict'.
            This method should be overridden in subclasses to implement dataset loading.
        """
        super().setup(stage)
        print(f"Setting up data for stage: {stage}...")

        # Load images and labels from file or cache for the specified stage
        if stage in ["fit", "validate"]:
            data = self._load_cached_dataset_splits(split='trainval') if self.cfg.enable_cache else self._load_original_dataset_split(split='trainval')
        else:
            # stage in ['test', 'predict']
            data = self._load_original_dataset_split(split=stage)
        self.data.update(data)

        if stage in ["fit", "validate"] and self.train_cfg.geometry_enabled:
            self.data["trainval_teacher_masks"] = self._load_teacher_masks(self.cfg.train_keys)
        if stage in ["fit", "validate"] and self.train_cfg.geometry_enabled:
            self.data["trainval_teacher_sdfs"] = self._load_teacher_sdfs(self.cfg.train_keys)

        # Define Datasets based on the stage
        if stage in ["fit"]:
            teacher_class_id = self.train_cfg.teacher_dense_class_id
            self.train_dataset = SparsePatchDataset(
            images=self.data["trainval_images"],
            labels=self.data["trainval_labels"],
            teacher_masks=self.data.get("trainval_teacher_masks"),
            teacher_sdfs=self.data.get("trainval_teacher_sdfs"),
            patch_size=self.cfg.patch_size,
            label_size=1,

            n_classes=self.cfg.n_classes,
            ignore_lbl=-1,
            indices_dict=self.data["train_idx"],

            dim=self.cfg.dim,
            samples_per_class=self.cfg.samples_per_class_training,

            teacher_class_id=teacher_class_id,
            teacher_samples_per_slice=self.train_cfg.teacher_samples_per_slice,
            input_float32=not self.train_cfg.amp,
            )
        if stage in ["fit", "validate"]:
            teacher_class_id = self.train_cfg.teacher_dense_class_id
            self.val_dataset = SparsePatchDataset(
                images=self.data["trainval_images"],
                labels=self.data["trainval_labels"],
                teacher_masks=self.data.get("trainval_teacher_masks"),
                teacher_sdfs=self.data.get("trainval_teacher_sdfs"),
                patch_size=self.cfg.patch_size,
                label_size=1,

                n_classes=self.cfg.n_classes,
                ignore_lbl=-1,
                indices_dict=self.data["val_idx"],
                dim=self.cfg.dim,
                samples_per_class=self.cfg.samples_per_class_validation,
                input_float32=not self.train_cfg.amp,

                teacher_class_id=teacher_class_id,
            )
            self.full_val_dataset = PredictionDataset(
                images=self.data["trainval_images"],
                labels=self.data["trainval_labels"],
                teacher_masks=self.data.get("trainval_teacher_masks"),
                teacher_sdfs=self.data.get("trainval_teacher_sdfs"),
                keys=self.cfg.train_keys,
                masks=self._build_center_val_slice_mask(),
                patch_size=self.cfg.patch_size,
                dim=self.cfg.dim,
                ignore_lbl=-1,
            )
        if stage in ["test", "predict"]:
            inference_dataset = (ReflectPredictionDataset
                if getattr(self.cfg, "prediction_padding", "valid") == "reflect"
                else PredictionDataset)
            # Define the mask for test dataset based on center slice, stepping, and half depth
            
            # Currently, the only thing that differs between test and predict datasets is the region of interest (mask)
            
            
            if stage == "test":
                # Define test region. Masking based on label is done in the dataset class
               
                # NOTICE: These images are NOT normalized! 
                # Normalization is done in the test/predict dataset class using the statistics stored in the LVAE model
                self.test_dataset = inference_dataset(
                    images=self.data[f"test_images"],
                    labels=self.data[f"test_labels"],
                    teacher_masks=self.data.get("test_teacher_masks"),
                    teacher_sdfs=self.data.get("test_teacher_sdfs"),
                    keys=self.cfg.test_keys,
                    masks=self._build_slice_mask(stage=stage),
                    patch_size=self.cfg.patch_size,
                    dim=self.cfg.dim,
                    ignore_lbl=-1,
                )
            else:  # stage == "predict"
                # Define predict region. Masking based on label is done in the dataset class
               
                # NOTICE: These images are NOT normalized! 
                # Normalization is done in the test/predict dataset class using the statistics stored in the LVAE model
                # Also we use the same image for test and prediction to avoid loading twice
                self.predict_dataset = inference_dataset(
                    images=self.data[f"test_images"],
                    labels=self.data[f"test_labels"],
                    teacher_masks=self.data.get("test_teacher_masks"),
                    teacher_sdfs=self.data.get("test_teacher_sdfs"),
                    keys=self.cfg.test_keys,
                    masks=self._build_slice_mask(stage=stage),
                    patch_size=self.cfg.patch_size,
                    dim=self.cfg.dim,
                    ignore_lbl=-1,
                )

    def _build_slice_mask(self, stage: str) -> Dict[str, Tuple[Union[slice, np.ndarray], slice, slice]]:
        """
            Build slice masks for test and predict datasets based on center slice, stepping, and half depth.
            (Stepping is applied in all three dimensions for consistency, and it's only supported for testing but not prediction.)

            Args:
                stage (str): One of 'test' or 'predict'.
            Returns:
                masks (dict): Dictionary mapping keys to slice masks.
        """
        masks = {}
        keys = self.cfg.test_keys # We use test_keys for both test and predict stages
        assert stage in ['test', 'predict'], "Stage must be either 'test' or 'predict'."

        for k, key in enumerate(keys):
            cs = self.cfg.test_center_slices[k] if stage == "test" else self.cfg.predict_center_slices[k] # center slice of the region to segment
            hd = self.cfg.test_half_depths[k] if stage == "test" else self.cfg.predict_half_depths[k] # half depth of the region to segment
            stp = self.cfg.test_steppings[k] if stage == "test" else 1 # No stepping for prediction
            if cs is None:
                # If center slice is None, use the whole volume
                masks[key] = (slice(None, None, stp),
                              slice(None, None, stp),
                              slice(None, None, stp))
            else:
                masks[key] = (slice(cs-hd, cs+hd+1, stp),
                            slice(None, None, stp),
                            slice(None, None, stp))
        return masks

    def _score_validation_slice(self, label_volume: np.ndarray, z_index: int) -> Tuple[int, float, int]:
        """
            Score a validation slice using GT-derived heuristics.
            Priority:
              1. more semantic classes present
              2. more balanced class distribution
              3. larger labeled area
        """
        slice_labels = np.asarray(label_volume[int(z_index)])
        valid_labels = slice_labels[slice_labels != -1]
        if valid_labels.size == 0:
            return 0, 0.0, 0

        valid_labels = valid_labels.astype(np.int16, copy=False)
        _, counts = np.unique(valid_labels, return_counts=True)
        class_count = int(len(counts))
        probs = counts.astype(np.float64) / counts.sum()
        entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        labeled_area = int(valid_labels.size)
        return class_count, entropy, labeled_area

    def _pick_representative_validation_slices(
        self,
        label_volume: np.ndarray,
        val_indices: np.ndarray,
        n_target_slices: int,
    ) -> np.ndarray:
        """
            Cover the full held-out z-range with strata and pick one representative
            slice per stratum using a cheap class-aware score.
        """
        sorted_indices = np.sort(np.unique(val_indices.astype(int)))
        if sorted_indices.size <= n_target_slices:
            return sorted_indices

        selected = []
        for chunk in np.array_split(sorted_indices, n_target_slices):
            if len(chunk) == 0:
                continue
            midpoint = float(chunk.mean())
            best_z = max(
                chunk.tolist(),
                key=lambda z: (
                    *self._score_validation_slice(label_volume, int(z)),
                    -abs(int(z) - midpoint),
                ),
            )
            selected.append(int(best_z))

        return np.array(sorted(selected), dtype=int)

    def _build_center_val_slice_mask(self) -> Dict[str, Tuple[Union[slice, np.ndarray], slice, slice]]:
        """
            Build lightweight full-validation masks from the cached validation split.
            We cover the held-out z-range with a small stratified sample and pick
            representative slices using GT class coverage and class-balance
            heuristics. Spatial positions are still subsampled aggressively so this
            metric remains cheap enough to run every epoch.
        """
        masks = {}
        n_center_slices = 15
        spatial_stride = 16
        for key in self.cfg.train_keys:
            val_indices = np.array(self.data["val_idx"][key]).astype(int)
            if val_indices.size == 0:
                raise ValueError(f"No validation slices available for key {key}.")

            selected_slices = self._pick_representative_validation_slices(
                label_volume=self.data["trainval_labels"][key],
                val_indices=val_indices,
                n_target_slices=n_center_slices,
            )
            print(f"Full validation representative slices for {key}: {selected_slices.tolist()}")
            masks[key] = (
                selected_slices,
                slice(None, None, spatial_stride),
                slice(None, None, spatial_stride),
            )
        return masks

    def _cache_dataset_splits(self, data_to_cache: Dict):
        assert self.cfg.cache_dir is not None, (
            "cache_dir must be specified to cache dataset splits."
        )
        assert Path(self.cfg.cache_dir).resolve() != Path(self.cfg.data_dir).resolve(), (
            "cache_dir and data_dir must not be the same."
        )
        Path(self.cfg.cache_dir).mkdir(parents=True, exist_ok=True)

        # Save train_idx, val_idx, data_mean, data_std to cache_dir
        np.save(self.cache_dirs["train_idx"], data_to_cache["train_idx"])
        np.save(self.cache_dirs["val_idx"], data_to_cache["val_idx"])
        np.save(self.cache_dirs["data_mean"], data_to_cache["data_mean"])
        np.save(self.cache_dirs["data_std"], data_to_cache["data_std"])
        for key in self.cfg.train_keys:
            tiff.imwrite(
                self.cache_dirs[f"{key}_normalized"],
                data_to_cache["trainval_images"][key].astype(np.float16),
            )
            tiff.imwrite(
                self.cache_dirs[f"{key}_labels"],
                data_to_cache["trainval_labels"][key].astype(np.float16),
            )

    def _load_original_dataset_split(self, split: Literal['trainval', 'test', 'predict']):
        """
            Defines how to load the original dataset splits from data_dir.
            This function should be overridden in subclasses to implement dataset-specific loading logic when passing key / path pairs from config is not enough.

            Args:
                split (str): One of 'trainval', 'test', 'predict'.
            Returns:
                result (dict): Dictionary containing loaded images and labels for the specified split.
        """
        result = {}

        if split == 'trainval':
            result["trainval_images"], result["trainval_labels"] = self._load_original_img_lbls(self.cfg.train_keys)
            result["train_idx"], result["val_idx"] = self._shuffle_and_split(
                                                                             result["trainval_labels"], 
                                                                             shuffle=self.cfg.dim == 2,
                                                                             )
            result["data_mean"], result["data_std"] = self._compute_statistics(
                                                                             images=result["trainval_images"], 
                                                                             train_idx=result["train_idx"]
                                                                            )
            result["trainval_images"] = self._normalize_data_inplace(
                                                                     images=result["trainval_images"], 
                                                                     data_mean=result["data_mean"], 
                                                                     data_std=result["data_std"]
                                                                     )
        elif split in ['test', 'predict']:
            result[f"test_images"], result[f"test_labels"] = self._load_original_img_lbls(self.cfg.test_keys)
        return result

    def _load_cached_dataset_splits(self, split: Literal['trainval', 'test', 'predict']) -> Dict:
        """
            Load cached dataset splits from cache_dir.

            Args:
                split (str): One of 'trainval', 'test', 'predict'.
            Returns:
                data (dict): Dictionary containing loaded images, labels, train_idx, val_idx, data_mean, data_std.
        """
        # TODO: Maybe support also caching for test and predict splits in the future
        if split != 'trainval':
            raise NotImplementedError("Cached loading is currently only implemented for 'trainval' split. Please load original data for other splits.")
        if not Path(self.cfg.cache_dir).resolve().exists():
            raise FileNotFoundError(
                f"Cache directory {self.cfg.cache_dir} does not exist."
            )
        # Load cached splits, mean, std from cache_dir
        data = {}
        data["data_mean"] = np.load(self.cache_dirs["data_mean"])
        data["data_std"] = np.load(self.cache_dirs["data_std"])
        print(f"Loaded cached data statistics from {self.cfg.cache_dir}.")
        if split == 'trainval':
            data["train_idx"] = np.load(self.cache_dirs["train_idx"], allow_pickle=True).item()
            data["val_idx"] = np.load(self.cache_dirs["val_idx"], allow_pickle=True).item()
            data[f"{split}_images"] = {}
            data[f"{split}_labels"] = {}
            keys = self.cfg.train_keys if split == 'trainval' else self.cfg.test_keys
            for key in keys:
                data[f"{split}_images"][key] = tiff.imread(self.cache_dirs[f"{key}_normalized"]).astype(np.float16)
                data[f"{split}_labels"][key] = tiff.imread(self.cache_dirs[f"{key}_labels"]).astype(np.float16)
            print(f"Loaded cached train/validation dataset splits from {self.cfg.cache_dir}.")
        return data
