"""Semantic metrics and frozen surface metrics on an explicitly defined domain."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import tifffile
from sparse2geo_stage1.geometry import surface_metrics


def evaluate(gt, pred, n_classes=4, border=32, spacing=(1.,1.,1.), tolerances=(1.,2.), empty='one', geometry=True):
    if gt.ndim != 3 or gt.shape != pred.shape:
        raise ValueError('GT and prediction must have the same ZYX shape')
    if border < 0 or min(gt.shape[1:]) <= 2*border:
        raise ValueError('XY border leaves no valid evaluation area')
    if len(spacing)!=3 or any(x<=0 for x in spacing) or any(x<0 for x in tolerances):
        raise ValueError('Spacing must be positive ZYX; tolerances must be nonnegative')
    valid=gt != -1
    if border:
        valid[:,:border,:]=False; valid[:,-border:,:]=False
        valid[:,:,:border]=False; valid[:,:,-border:]=False
    if not valid.any():
        raise ValueError('No valid evaluation voxels')
    classes=set(range(n_classes))
    if not set(np.unique(gt[valid]))<=classes or not set(np.unique(pred[valid]))<=classes:
        raise ValueError('Unknown labels or unpredicted voxels inside the evaluation domain')
    rows=[]
    for cid in range(n_classes):
        a=(gt==cid)&valid; b=(pred==cid)&valid
        na,nb,tp=int(a.sum()),int(b.sum()),int((a&b).sum())
        denominator=na+nb
        row=dict(class_id=cid,gt_voxels=na,pred_voxels=nb,intersection=tp,
                 dice=2*tp/denominator if denominator else (1.0 if empty=='one' else None))
        if geometry:
            try:
                metrics=surface_metrics(gt,pred,valid,cid,spacing,tolerances)
                row.update({k.removeprefix('class2_'):v for k,v in metrics.items()})
                row['geometry_status']='ok'
            except RuntimeError as error:
                row.update(assd=None,hd95=None,geometry_status=str(error))
                row.update({f'surface_dice_t{t:g}':None for t in tolerances})
        rows.append(row)
    return rows


def evaluate_files(gt_path,pred_path,output,profile='betaseg',n_classes=4,border=None,geometry=True):
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    gt,pred=tifffile.imread(gt_path),tifffile.imread(pred_path)
    border=(32 if profile=='betaseg' else 0) if border is None else border
    rows=evaluate(gt,pred,n_classes,border,empty='nan' if profile=='urocell' else 'one',geometry=geometry)
    values=[r['dice'] for r in rows if r['dice'] is not None]
    fg=[r['dice'] for r in rows[1:] if r['dice'] is not None]
    report=dict(profile=profile,full_z=True,xy_border=border,ignore_label=-1,spacing_zyx=[1,1,1],
        distance_unit='voxel',empty_dice='null' if profile=='urocell' else 'one',
        macro_dice=float(np.mean(values)) if values else None,
        foreground_macro_dice=float(np.mean(fg)) if fg else None,classes=rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report
