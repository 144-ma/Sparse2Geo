"""Final teacher representation: inside-positive, clipped to 16, unnormalized."""
import numpy as np
from scipy.ndimage import distance_transform_edt

SDF_CLIP = 16.0


def mask_to_sdf(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    inside = distance_transform_edt(mask)
    outside = distance_transform_edt(~mask)
    return np.clip(inside - outside, -SDF_CLIP, SDF_CLIP).astype(np.float32)
