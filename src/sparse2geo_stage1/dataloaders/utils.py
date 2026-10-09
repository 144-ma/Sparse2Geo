"""Batch the fixed seven-field sparse/teacher anchor samples."""
import torch


def flex_collate(batch):
    if not batch or any(len(sample) != 7 for sample in batch):
        raise ValueError("Expected seven-field sparse/teacher samples")
    return tuple(torch.stack([b[i] for b in batch], dim=0) if i == 3
                 else torch.cat([b[i] for b in batch], dim=0) for i in range(7))
