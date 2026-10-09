"""Freeze full-volume aggregated masks and clipped, unnormalized SDFs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import tifffile
from sparse2geo_stage1.sdf import mask_to_sdf, SDF_CLIP


def build_teacher(mask_path, run_root, key, class_id=2):
    if not key or key in {'.','..'} or '/' in key or '\\' in key:
        raise ValueError('key must be a single volume identifier')
    if class_id < 0:
        raise ValueError('class_id must be nonnegative')
    mask_path, run_root = Path(mask_path), Path(run_root)
    mask = tifffile.imread(mask_path)
    if mask.ndim != 3 or not set(np.unique(mask)) <= {0,1}:
        raise ValueError('Expected a full-volume ZYX binary aggregation, not a slab or instance labels')
    if not mask.any() or mask.all():
        raise ValueError('Teacher mask must contain both foreground and background')
    outputs=[run_root/'teacher_masks'/key/f'{key}_class{class_id}_teacher_mask.tif',
             run_root/'teacher_sdfs'/key/f'{key}_class{class_id}_teacher_sdf.tif']
    manifest = outputs[1].with_suffix('.json')
    if any(p.exists() for p in outputs+[manifest]):
        raise FileExistsError(f'Teacher already exists for {key}; choose a fresh run directory')
    sdf=mask_to_sdf(mask)
    for path, value in zip(outputs,[mask.astype(np.uint8),sdf]):
        path.parent.mkdir(parents=True,exist_ok=True)
        tifffile.imwrite(path,value,photometric='minisblack')
    record={'key':key,'class_id':class_id,'shape_zyx':list(mask.shape),'clip':SDF_CLIP,
            'normalized':False,'sign':'inside_positive_outside_negative',
            'source':str(mask_path.resolve()),'source_sha256':hashlib.sha256(mask_path.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record
