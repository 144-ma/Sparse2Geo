from sparse2geo_stage1.config.base import BaseEPSConfig
from pydantic import Field, ConfigDict
from typing import List, Optional, Literal, Dict, Tuple, Union
from pathlib import Path
import yaml

class BaseEPSDatasetConfig(BaseEPSConfig):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    dim: int = Field(..., description="Dimensionality of the data (2D or 3D)")
    data_dir: str = Field(..., description="Path to the dataset directory")
    cache_dir: Optional[str] = Field(..., description="Path to cache directory where normalized data and split indices are stored")
    teacher_mask_dir: Optional[str] = Field(default=None, description="Optional directory containing per-volume teacher masks.")
    teacher_sdf_dir: Optional[str] = Field(default=None, description="Optional directory containing per-volume teacher SDF volumes.")
    enable_cache: bool = Field(..., description="Whether to use/store cached dataset splits if available. Set to false to preserve disk space.")
    train_keys: List[str] = Field(..., description="List of dataset keys to load for training")
    test_keys: List[str] = Field(..., description="List of dataset keys to load for testing")
    test_center_slices: List[Union[int, None]] = Field(..., description="Center slice index for testing dataset. (one for each test_key). If None, use the whole volume")
    test_steppings: List[int] = Field(..., description="Stepping value for slicing the test dataset (each one applies in all dimensions, only for testing). (One for each test_key)")
    test_half_depths: List[int] = Field(..., description="Half depth of the test volume to consider around the center slice (applies in Z dimension for testing). (One for each test_key)")
    predict_center_slices: List[Union[int, None]] = Field(..., description="Center slice index for prediction dataset (one for each test_key). If None, use the whole volume")
    predict_half_depths: List[int] = Field(..., description="Half depth of the prediction volume to consider around the center slice (applies in Z dimension for prediction). (One for each test_key)")
    seed: int = Field(..., description="Random seed for shuffling the dataset")
    train_to_val_ratio: float = Field(..., description="Ratio of training to validation data split. Used only when not using cached data. Delete your cache to re-split the data.")
    patch_size: int = Field(..., description="Size of the patches to extract from the images")
    n_channels: int = Field(..., description="Number of image channels in the dataset")
    n_classes: int = Field(..., description="Number of segmentation classes in the dataset")
    samples_per_class_validation: Optional[Dict[int, int]] = Field(..., description="Number of samples per class for validation dataset.")
    samples_per_class_training: Optional[Dict[int, int]] = Field(..., description="Number of samples per class for training dataset.")

    @classmethod
    def from_yaml(cls, yaml_path: str):
        """Load dataset configuration from a YAML file."""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        config_dict["config_yaml_path"] = yaml_path
        dataset_type = config_dict.pop("type", None)
        if dataset_type == "VolumeDatasetConfig":
            return VolumeDatasetConfig(**config_dict)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

    def get_image_label_paths(self, keys: List[str]) -> Dict[str, Tuple[Path, Path]]:
        """
            Returns the image and label file paths for the specified keys (that corresponds to train_keys and test_keys).
            Must be implemented in subclasses.

            Args:
                keys (List[str]): The dataset keys for which to get the paths.
            Returns:
                Dict[str, Tuple[Path, Path]]: A dictionary mapping dataset keys to their corresponding image and label file paths.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

class VolumeDatasetConfig(BaseEPSDatasetConfig):
    """Single-channel ZYX TIFF data with configurable file paths and splits."""
    dim: Literal[2] = 2
    data_dir: str = Field(..., description="Path to the dataset directory")
    cache_dir: Optional[str] = Field(None, description="Path to cache directory where normalized data and split indices are stored")
    teacher_mask_dir: Optional[str] = Field(None, description="Optional directory containing per-volume teacher masks.")
    teacher_sdf_dir: Optional[str] = Field(None, description="Optional directory containing per-volume teacher SDF volumes.")
    enable_cache: bool = Field(True, description="Whether to use/store cached dataset splits if available. Set to false to preserve disk space.")
    patch_size: Literal[64] = 64
    n_channels: Literal[1] = 1
    samples_per_class_training: Optional[Dict[int, int]] = Field(..., description="Number of samples per class for training dataset.")
    samples_per_class_validation: Optional[Dict[int, int]] = Field(..., description="Number of samples per class for validation dataset.")
    
    image_pattern: str = Field(..., description="Image path template with {key} and optional {split}")
    label_pattern: str = Field(..., description="Label path template with {key} and optional {split}")
    prediction_padding: Literal["valid", "reflect"] = "valid"

    def get_image_label_paths(self, keys):
        paths = {}
        for key in keys:
            if key in self.train_keys:
                split = "train"
            elif key in self.test_keys:
                split = "test"
            else:
                raise ValueError(f"Unknown volume key: {key}")
            values = dict(key=key, split=split)
            paths[key] = (Path(self.data_dir) / self.image_pattern.format(**values),
                          Path(self.data_dir) / self.label_pattern.format(**values))
        return paths
