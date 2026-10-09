import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
from glob import glob
import numpy as np
import torch
import torch.nn.functional as F
import random
from collections import Counter
from typing import Dict, List, Tuple, Iterable, Any, Union

class SparsePatchDataset(Dataset):
    """Human/teacher anchor patches with the final experiment's coordinate sequence.

    Neighbor rejection is part of the historical anchor selection protocol:
    radius 5, seven neighbors. It is not an optional neighbor-training mode.
    """
    def __init__(
        self,
        images,
        labels,
        teacher_masks=None,
        teacher_sdfs=None,
        patch_size=64,
        label_size=1,
        n_classes=4,
        ignore_lbl=-1,
        indices_dict=None,
        dim=2,
        seed = 42,
        samples_per_class: Dict[int, int] = {1: 2},
        teacher_class_id: int = 2,
        teacher_samples_per_slice: int = 1,
        input_float32: bool = False,
    ):
        self.patch_size = patch_size
        self.input_float32 = input_float32
        self.label_size = label_size
        self.offset = self.patch_size // 2 - self.label_size
        self.images = images
        self.labels = labels
        self.teacher_masks = teacher_masks or {}
        self.teacher_sdfs = teacher_sdfs or {}
        self.ignore_lbl = ignore_lbl
        self.n_classes = n_classes
        self.teacher_class_id = teacher_class_id
        self.teacher_samples_per_slice = teacher_samples_per_slice
        # Convert back to sorted numpy array if needed
        self.unique_vals = np.array(range(n_classes))
        self.indices_dict = indices_dict or {}
        self.radius = 5
        self.n_neighbors = 7
        self.seed = seed
        self.rng = random.Random(self.seed)
        self.samples_per_class = samples_per_class  # Per-class budgets come from the dataset profile.
        self.default_samples_per_class: int = 1  # We take 1 sample per class per slice
        self.dim = dim
        self.groups = self._prepare_metadata()
        self.n_label_per_class = {
            c: len([g for g in self.groups if g["labels"][0] == c])
            for c in range(self.n_classes)
        }
        self.anchor_indices_by_label = {
            c: [i for i, g in enumerate(self.groups) if g["labels"][0] == c]
            for c in range(self.n_classes)
        }




    def _is_valid_coord(self, name, z, y, x, Z, H, W, allow_unlabeled: bool = False):
        """
            Check if the coordinate (z,y,x) is valid:
            - full patch is inside bounds
            - center voxel is not ignore_lbl
        """
        valid = (
            self.offset <= y < H - self.offset - 1 and self.offset <= x < W - self.offset - 1
        )

        if self.dim == 3:
            valid = valid and (self.offset <= z < Z - self.offset - 1)

        in_cell = True if allow_unlabeled else (self.labels[name][z, y, x] != self.ignore_lbl)

        # TODO: Implement mask consistency
        #unique_label_area = self.labels[name][z, x : x + self.label_size, y : y + self.label_size]
        #consistent_mask = np.all(unique_label_area == unique_label_area[0, 0])

        return valid and in_cell


    def __len__(self):
        return len(self.groups)

    def patch_at(self, img_stack, z, y, x):
        if self.dim == 2:
            p = img_stack[
                z,
                y - self.offset : y + self.offset + 2,
                x - self.offset : x + self.offset + 2,
            ]
            value = torch.from_numpy(p).unsqueeze(0)
            # Preserve the historical AMP dtype; convert only for explicit non-AMP runs.
            return value.float() if getattr(self, "input_float32", False) else value
        else:  # 3D
            p = img_stack[
                z - self.offset : z + self.offset + 2,
                y - self.offset : y + self.offset + 2,
                x - self.offset : x + self.offset + 2,
            ]
            value = torch.from_numpy(p).unsqueeze(0)
            return value.float() if getattr(self, "input_float32", False) else value

    def teacher_patch_at(self, teacher_vol, z, y, x):
        if teacher_vol is None:
            if self.dim == 2:
                size = self.patch_size
                return torch.zeros((1, size, size), dtype=torch.float32)
            size = self.patch_size
            return torch.zeros((1, size, size, size), dtype=torch.float32)
        if teacher_vol.ndim == 4:
            if self.dim == 2:
                p = teacher_vol[
                    :,
                    z,
                    y - self.offset : y + self.offset + 2,
                    x - self.offset : x + self.offset + 2,
                ]
                return torch.from_numpy(p).float()
            p = teacher_vol[
                :,
                z - self.offset : z + self.offset + 2,
                y - self.offset : y + self.offset + 2,
                x - self.offset : x + self.offset + 2,
            ]
            return torch.from_numpy(p).float()
        return self.patch_at(teacher_vol, z, y, x).float()

    def __getitem__(self, idx):
        g = self.groups[idx]
        name, z = g["name"], int(g["z"])
        img_vol = self.images[name]
        lbl_vol = self.labels[name]
        teacher_vol = self.teacher_masks.get(name, None)
        teacher_sdf_vol = self.teacher_sdfs.get(name, None)

        cz, cy, cx = map(int, g["coords"][0])
        patch = self.patch_at(img_vol, cz, cy, cx).unsqueeze(0)  # [1, Z, H, W]  <-- extra dim
        label = torch.tensor([int(g["labels"][0])], dtype=torch.long)  # [1]
        segment = self.patch_at(lbl_vol, cz, cy, cx).unsqueeze(0)  # [1, Z, H, W]
        teacher_target = self._teacher_target_at(teacher_vol, cz, cy, cx)
        teacher_dense_mask = self.teacher_patch_at(teacher_vol, cz, cy, cx).unsqueeze(0)
        teacher_dense_sdf = self.teacher_patch_at(teacher_sdf_vol, cz, cy, cx).unsqueeze(0)
        return patch, label, segment, torch.tensor(g["coords"][0]), teacher_target, teacher_dense_mask, teacher_dense_sdf

    def _teacher_target_at(self, teacher_vol, z, y, x):
        if teacher_vol is None:
            return torch.tensor([-1], dtype=torch.long)
        if teacher_vol.ndim == 4:
            target = self.teacher_class_id if np.any(teacher_vol[:, z, y, x] > 0) else -1
        else:
            target = self.teacher_class_id if teacher_vol[z, y, x] > 0 else -1
        return torch.tensor([target], dtype=torch.long)

    def _prepare_metadata(self) -> List[dict]:
        groups: List[dict] = []

        for name, z_list in self.indices_dict.items():
            img = self.images[name]
            lbl = self.labels[name]
            teacher = self.teacher_masks.get(name, None)
            Z, H, W = img.shape

            used_coords = set()
            for cz in z_list:   
                stack = lbl[cz]

                for c in range(self.n_classes):
                    for cy, cx in self._sample_coords_for_class(stack, c):
                        if not self._is_valid_coord(name, cz, cy, cx, Z, H, W):
                            continue
                        if (cz, cy, cx) in used_coords:
                            continue
                        
                        used_coords.add((int(cz), cy, cx))
                        neighbors = self._sample_neighbors(
                            name=name,
                            cz=cz,
                            cy=cy,
                            cx=cx,
                            Z=Z,
                            H=H,
                            W=W,
                            used_coords=used_coords,
                            lbl=lbl,
                            k=self.n_neighbors,  # Number of neighbors to sample
                            max_tries=100,
                        )

                        if len(neighbors) == self.n_neighbors:
                            groups.append(
                                self._make_group_record(
                                    name=name,
                                    cz=cz,
                                    cy=cy,
                                    cx=cx,
                                    c=c,
                                    neighbors=neighbors,
                                )
                            )

                if teacher is not None:
                    if teacher.ndim == 4:
                        teacher_stack = teacher[:, cz].max(axis=0)
                    else:
                        teacher_stack = teacher[cz]
                    for cy, cx in self._sample_teacher_coords_for_slice(teacher_stack):
                        if not self._is_valid_coord(name, cz, cy, cx, Z, H, W, allow_unlabeled=True):
                            continue
                        if (cz, cy, cx) in used_coords:
                            continue

                        used_coords.add((int(cz), cy, cx))
                        neighbors = self._sample_neighbors(
                            name=name,
                            cz=cz,
                            cy=cy,
                            cx=cx,
                            Z=Z,
                            H=H,
                            W=W,
                            used_coords=used_coords,
                            lbl=lbl,
                            k=self.n_neighbors,
                            max_tries=100,
                        )

                        if len(neighbors) == self.n_neighbors:
                            record = self._make_group_record(
                                name=name,
                                cz=cz,
                                cy=cy,
                                cx=cx,
                                c=-1,
                                neighbors=neighbors,
                            )
                            record["is_teacher"] = True
                            groups.append(record)

        self._report_class_counts(groups)
        return groups


    def _sample_coords_for_class(
        self, stack: np.ndarray, c: int
    ) -> Iterable[Tuple[int, int]]:
        """Return up to N (y, x) coordinates for class c from a 2D label stack."""

        n_needed = getattr(self, "samples_per_class", {}).get(
            c,
            getattr(
                self,
                "default_samples_per_class",
            ),  # TODO
        )

        label_coords = np.argwhere(stack == c)
        if len(label_coords) < n_needed:
            return []  # not enough to sample

        idx = self.rng.sample(range(len(label_coords)), n_needed)
        sampled = label_coords[idx]
        return [(int(y), int(x)) for (y, x) in sampled]

    def _sample_teacher_coords_for_slice(self, teacher_stack: np.ndarray) -> Iterable[Tuple[int, int]]:
        n_needed = max(int(self.teacher_samples_per_slice), 0)
        if n_needed == 0:
            return []

        teacher_coords = np.argwhere(teacher_stack > 0)
        if len(teacher_coords) == 0:
            return []
        if len(teacher_coords) <= n_needed:
            sampled = teacher_coords
        else:
            idx = self.rng.sample(range(len(teacher_coords)), n_needed)
            sampled = teacher_coords[idx]
        return [(int(y), int(x)) for (y, x) in sampled]

    def _sample_neighbors(
        self,
        name: str,
        cz: int,
        cy: int,
        cx: int,
        Z:int,
        H: int,
        W: int,
        used_coords: set,
        lbl: np.ndarray,
        k: int = 3,
        max_tries: int = 100,
    ) -> List[Dict[str, int]]:
        """Randomly sample up to k valid nearby coordinates within a disk (radius=self.radius)."""
        neighbors: List[Dict[str, int]] = []
        tries = 0

        while len(neighbors) < k and tries < max_tries:
            dz = self.rng.randint(-self.radius, self.radius) if self.dim ==3 else 0
            dy = self.rng.randint(-self.radius, self.radius)
            dx = self.rng.randint(-self.radius, self.radius)

            # reject outside disk or center itself
            if dx * dx + dy * dy + dz * dz > self.radius * self.radius or (dx == 0 and dy == 0 and (dz == 0 if self.dim==3 else False)):
                tries += 1
                continue

            nz, ny, nx = cz + dz, cy + dy, cx + dx
            coord = (nz, ny, nx)
            
            if coord in used_coords:
                tries += 1
                continue

            if self._is_valid_coord(name, nz, ny, nx, Z, H, W):
                used_coords.add(coord)
                neighbors.append(
                    {
                        "z": int(nz),
                        "y": int(ny),
                        "x": int(nx),
                        "label": int(lbl[nz, ny, nx].item()),
                    }
                )

            tries += 1

        return neighbors

    def _make_group_record(
        self,
        name: str,
        cz: int,
        cy: int,
        cx: int,
        c: int,
        neighbors: List[Dict[str, int]],
    ) -> Dict[str, Any]:
        """Create the output dict for one (center + neighbors) group."""
        return {
            "name": name,
            "z": int(cz),
            "coords": [(int(cz), int(cy), int(cx))] + [(n["z"], n["y"], n["x"]) for n in neighbors],
            "labels": [int(c)] + [n["label"] for n in neighbors],
        }

    def _report_class_counts(self, groups: List[dict]) -> None:
        """Print class counts for centers and neighbors separately."""
        centers = [g["labels"][0] for g in groups]
        neighbors = [lab for g in groups for lab in g["labels"][1:]]

        for title, labs in (("anchors", centers), ("neighbors", neighbors)):
            counts = Counter(labs)
            for k in sorted(counts):
                print(f"  Class {k} ({title}): {counts[k]} samples")



class PredictionDataset(Dataset):
    """
        Yields 2D or 3D patches whose center has label != -1 and full patch is inside bounds.
        It optionally mask the image to a specific z slice for faster testing.

        image: (C,Z,H,W) or (Z,1,H,W)

            Args: 
                images: dict of np.ndarrays
                    Key: image name, 
                    Value: Image volume of shape (C,Z,H,W) or (Z,H,W)
                labels: dict of np.ndarrays
                    Key: image name,
                    Value: Label volume of shape (Z,H,W) or (1,Z,H,W)
                keys: List[str] (optional)
                    List of image names to keep ordering (if None, use keys from images dict).
                masks: Dict[str, Union[slice, None]] (optional)
                    Key: image name,
                    Value: If slice, only consider this z slice for patch extraction (for faster testing).
                    Constraint on label > -1 still apply. If None, consider all slices.
                patch_size: int
                    Size of the extracted patches (assumed cubic or square).
                dim: int
                    2 or 3 for 2D or 3D patches.
                ignore_lbl: int
                    Label value to ignore when extracting patches.
    """

    def __init__(self,
                 images, 
                 labels,
                 teacher_masks=None,
                 teacher_sdfs=None,
                 keys: List[str] = None,
                 masks: Dict[str, Union[slice, None]] = None,
                 patch_size=64, 
                 dim=2,
                 ignore_lbl=-1):
        self.dim = dim
        self.ignore_lbl = ignore_lbl
        self.images = images
        self.labels = labels
        self.teacher_masks = teacher_masks or {}
        self.teacher_sdfs = teacher_sdfs or {}
        self.masks = masks

        self.ps = int(patch_size)
        assert self.ps % 2 == 0, "Patch size must be even; center is (ps/2-1, ps/2-1)."
        self.half = self.ps // 2  # 32 for 64x64 -> center at (31,31)
       
        self.images = self._fix_images_shape(self.images)
        self.labels = self._fix_images_shape(self.labels)
        self.teacher_masks = self._fix_images_shape(self.teacher_masks)
        self.teacher_sdfs = self._fix_images_shape(self.teacher_sdfs)
        self.masks = self._fix_mask_shape(self.masks)

        # Precompute all valid centers for all images
        self.centers = []

        for k in (self.images.keys() if keys is None else keys):
            centers = self._get_valid_centers(
                mask=self.masks.get(k, None) if self.masks is not None else None,
                label=self.labels[k]
            )
            for c in centers:
                self.centers.append((k, c[0], c[1], c[2]))  # (key, z, y, x)

    def _get_valid_centers(self, mask, label):
        """
            Get the valid centers for each image based on the mask and label.
            A valid center is one where:
                - label != ignore_lbl
                - full patch is inside bounds
                - mask is True (if provided)
        """
        final_mask = (label != self.ignore_lbl)
        C, Z, H, W = label.shape
        # Full patch inside y/x bounds. z bounds only matter for 3D patches.
        final_mask[:, :, :, :self.half] = False
        final_mask[:, :, :, W - self.half:] = False
        final_mask[:, :, :self.half, :] = False
        final_mask[:, :, H - self.half:, :] = False
        if self.dim == 3:
            final_mask[:, :self.half, :, :] = False
            final_mask[:, Z - self.half:, :, :] = False

        if mask is not None:
            mask_array = np.zeros_like(final_mask, dtype=bool)
            mask_array[mask] = True
            final_mask = final_mask & mask_array

        _, zs, ys, xs = np.where(final_mask)
        centers = np.stack([zs, ys, xs], axis=1).astype(np.int32)
        return centers

    def _fix_images_shape(self, images: dict) -> dict:
        fixed_images = {}
        for key, image in images.items():
            if image.ndim == 3:
                fixed_images[key] = image[None, ...]  # add channel dim
            else:
                fixed_images[key] = image
        return fixed_images

    def _fix_mask_shape(self, masks: dict) -> dict:
        if masks is not None:
            fixed_masks = {}
            for key, mask in masks.items():
                if mask is not None and len(mask) == 3:
                    fixed_masks[key] = (slice(None),) + mask  # add channel dim
                else:
                    fixed_masks[key] = mask
            return fixed_masks
        return masks
    
    def __len__(self):
        return len(self.centers)


    def __getitem__(self, idx):
        """
            Returns a tuple:
            patch, center_label, coordinates of center and segment for compatibility with SparsePatchDataset.
        """
        
        key, z, y, x = self.centers[idx]

        if self.dim == 3:
            z0, z1 = z - self.half, z + self.half
        else:
            z0, z1 = z, z + 1

        y0, y1 = y - self.half, y + self.half
        x0, x1 = x - self.half, x + self.half
        patch = self.images[key][:, z0:z1, y0:y1, x0:x1]
        patch = torch.from_numpy(patch).float()

        segment = self.labels[key][:, z0:z1, y0:y1, x0:x1]
        segment = torch.from_numpy(segment).long()


        center_label = torch.tensor(self.labels[key][:, z, y, x]).long()
        # Drop channel dim to get [B, D, H, W] in the DataLoader batches.
        # TODO: For multichannel this will return different shapes!
        if self.dim == 2:
            patch = patch.squeeze(-3)  # Return [H, W] to get [B, 1, H, W] in DataLoader (?)
            segment = segment.squeeze(-3)

        # return {"patch": patch, "z": int(z), "y": int(y), "x": int(x), "center_label": center_label}
        coords = torch.stack([torch.tensor(z), torch.tensor(y), torch.tensor(x)])
        return patch, center_label, segment, coords, key
