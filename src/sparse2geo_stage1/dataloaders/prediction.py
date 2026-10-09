"""Optional full-FOV adapter; training patch coordinates are unchanged."""
import numpy as np
import torch
from sparse2geo_stage1.dataloaders.datasets import PredictionDataset


class ReflectPredictionDataset(PredictionDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.dim != 2:
            raise ValueError("Reflect padding currently supports 2D patches only")
        pad = ((0, 0), (0, 0), (self.half, self.half), (self.half, self.half))
        self.padded_images = {k: np.pad(v, pad, mode='reflect') for k, v in self.images.items()}
        self.padded_labels = {k: np.pad(v, pad, mode='reflect') for k, v in self.labels.items()}

    def _get_valid_centers(self, mask, label):
        valid = label != self.ignore_lbl
        if mask is not None:
            roi = np.zeros_like(valid, dtype=bool)
            roi[mask] = True
            valid &= roi
        _, z, y, x = np.where(valid)
        return np.stack((z, y, x), axis=1).astype(np.int32)

    def __getitem__(self, index):
        key, z, y, x = self.centers[index]
        patch = self.padded_images[key][:, z, y:y+self.ps, x:x+self.ps]
        segment = self.padded_labels[key][:, z, y:y+self.ps, x:x+self.ps]
        return (torch.from_numpy(np.ascontiguousarray(patch)).float(),
                torch.as_tensor(self.labels[key][:, z, y, x]).long(),
                torch.from_numpy(np.ascontiguousarray(segment)).long(),
                torch.tensor([z, y, x]), key)
