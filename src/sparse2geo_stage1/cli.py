"""Small CLI; expensive training imports are loaded only for their command."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description='Sparse2Geo Stage I')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('run',help='Run the complete workflow or one stage from a single configuration')
    from sparse2geo_stage1.pipeline import add_arguments
    add_arguments(p)
    p=sub.add_parser('init',help='Generate portable initial, final and per-volume prediction configurations')
    p.add_argument('--profile',default='betaseg')
    p.add_argument('--data-root',required=True)
    p.add_argument('--run-root',required=True)
    p.add_argument('--config-root',help='Directory containing PROFILE/initial and PROFILE/fullsdf templates')
    p=sub.add_parser('check',help='Validate experiment settings and optionally input volumes')
    p.add_argument('--experiment',required=True);p.add_argument('--data',action='store_true')
    p.add_argument('--include-test',action='store_true')
    p=sub.add_parser('train',help='Train initial or Full-SDF model from scratch (supervised phase only)')
    p.add_argument('--experiment',required=True)
    p=sub.add_parser('predict',help='Predict configured volumes with the experiment data loader and GT validity mask')
    p.add_argument('--experiment',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--batch-size',type=int,default=512);p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('teacher',help='Freeze an aggregated full-volume binary mask and clip16 SDF')
    for name in ['mask','run-root','key']:p.add_argument('--'+name,required=True)
    p.add_argument('--class-id',type=int,default=2)
    p=sub.add_parser('evaluate',help='Evaluate one prediction with explicit dataset border policy')
    for name in ['gt','prediction','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--profile',choices=['betaseg','urocell','custom'],default='betaseg')
    p.add_argument('--n-classes',type=int,default=4);p.add_argument('--border',type=int)
    p.add_argument('--no-geometry',action='store_true')
    args=parser.parse_args()
    if args.command=='run':
        from sparse2geo_stage1.pipeline import run_pipeline
        result=run_pipeline(args)
    elif args.command=='init':
        from sparse2geo_stage1.workflow import initialize
        result=str(initialize(args.profile,args.data_root,args.run_root,args.config_root))
    elif args.command=='check':
        from sparse2geo_stage1.workflow import load_experiment,check_data
        exp,train,data,model=load_experiment(args.experiment)
        result=check_data(args.experiment,args.include_test) if args.data else dict(
            model=train.model_name,classes=data.n_classes,teacher_sdf=train.geometry_enabled,
            sdf_weight=train.teacher_sdf_loss_weight,consistency_weight=train.teacher_sdf_seg_consistency_weight)
    elif args.command=='train':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        from sparse2geo_stage1.workflow import load_experiment,check_data
        exp,*_=load_experiment(args.experiment)
        if exp.best_checkpoint_path('supervised').exists():
            raise FileExistsError('Training checkpoint already exists; use a fresh run directory')
        check_data(args.experiment)
        from sparse2geo_stage1.train import train
        train(exp)
        result=str(exp.best_checkpoint_path('supervised'))
    elif args.command=='predict':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import torch
        import lightning as L
        from sparse2geo_stage1.workflow import load_experiment
        from sparse2geo_stage1.predict import predict_volume
        checkpoint=Path(args.checkpoint).resolve()
        if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
        exp,*_=load_experiment(args.experiment)
        output_dir=exp.outputs_dir/'predictions'/checkpoint.stem
        if output_dir.exists(): raise FileExistsError(output_dir)
        L.seed_everything(args.seed,workers=True)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True,warn_only=True)
        predict_volume(exp,checkpoint,batch_size=args.batch_size)
        result=str(exp.outputs_dir)
    elif args.command=='teacher':
        from sparse2geo_stage1.teacher import build_teacher
        result=build_teacher(args.mask,args.run_root,args.key,args.class_id)
    else:
        from sparse2geo_stage1.evaluate import evaluate_files
        result=evaluate_files(args.gt,args.prediction,args.output,args.profile,args.n_classes,
            args.border,not args.no_geometry)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
