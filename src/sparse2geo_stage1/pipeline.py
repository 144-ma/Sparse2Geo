"""Public pipeline entry point, independent of the checkout's scripts directory."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

STAGES = ('initialize', 'initial', 'teacher-predict', 'aggregate', 'teacher',
          'fullsdf', 'predict', 'evaluate')
FIELDS = {'profile', 'data_root', 'run_root', 'train_python', 'geometry_python',
          'usegment_root', 'batch_size'}


def add_arguments(parser):
    parser.add_argument('--config', type=Path, help='Pipeline YAML; paths are relative to this file')
    parser.add_argument('--profile', choices=['betaseg', 'urocell'])
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--train-python')
    parser.add_argument('--geometry-python')
    parser.add_argument('--usegment-root', type=Path)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--stage', choices=STAGES + ('all',), default='all')


def resolve_settings(args):
    settings = {}
    base = Path.cwd()
    if args.config:
        config = args.config.resolve()
        base = config.parent
        settings = yaml.safe_load(config.read_text(encoding='utf-8'))
        if not isinstance(settings, dict):
            raise ValueError('Pipeline configuration must be a YAML mapping')
        unknown = set(settings) - FIELDS
        if unknown:
            raise ValueError(f'Unknown pipeline settings: {sorted(unknown)}')
    for name in FIELDS:
        value = getattr(args, name, None)
        if value is not None:
            settings[name] = value
            # Explicit CLI paths are relative to the invoking directory.
            if name in ('data_root', 'run_root', 'usegment_root'):
                settings[name] = str(Path(value).resolve())
            elif name.endswith('_python') and ('/' in value or '\\' in value):
                settings[name] = str(Path(value).resolve())
    for name in ('profile', 'data_root', 'run_root', 'geometry_python'):
        if not settings.get(name):
            raise ValueError(f'Missing pipeline setting: {name}')
    if settings['profile'] not in ('betaseg', 'urocell'):
        raise ValueError('Pipeline profile must be betaseg or urocell')
    settings.setdefault('train_python', sys.executable)
    settings.setdefault('batch_size', 512)
    if type(settings['batch_size']) is not int or settings['batch_size'] <= 0:
        raise ValueError('batch_size must be a positive integer')
    for name in ('data_root', 'run_root', 'usegment_root'):
        if settings.get(name):
            settings[name] = (base / Path(settings[name])).resolve()
    for name in ('train_python', 'geometry_python'):
        value = settings[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f'{name} must name a Python executable')
        if '/' in value or '\\' in value:
            settings[name] = str((base / value).resolve())
    return settings


def run_pipeline(args):
    settings = resolve_settings(args)
    run = settings['run_root']
    train_python = settings['train_python']
    geometry_python = settings['geometry_python']
    package_parent = Path(__file__).resolve().parents[1]
    vendor = package_parent.parent / 'third_party/u_segment3d'
    usegment_root = settings.get('usegment_root')
    if usegment_root is None and vendor.is_dir():
        usegment_root = vendor
    env = dict(os.environ)
    env['PYTHONPATH'] = str(package_parent) + os.pathsep + env.get('PYTHONPATH', '')
    env.setdefault('PYTHONHASHSEED', '42')
    env.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    env.setdefault('MPLBACKEND', 'Agg')

    def execute(python, *arguments):
        command = [str(python), *map(str, arguments)]
        print(json.dumps(command, ensure_ascii=False), flush=True)
        subprocess.run(command, env=env, check=True)

    def cli(python, *arguments):
        execute(python, '-m', 'sparse2geo_stage1', *arguments)

    def read_yaml(path):
        return yaml.safe_load(path.read_text(encoding='utf-8'))

    def checkpoint(phase):
        name = read_yaml(run / phase / 'train.yaml')['model_name']
        return run / phase / 'checkpoints/exp_config' / name / 'best_supervised.ckpt'

    def prediction(phase, key):
        name = read_yaml(run / phase / 'train.yaml')['model_name']
        return run / (phase + '_predict') / key / 'outputs/exp_config' / name / 'predictions/best_supervised' / f'{key}.tif'

    for stage in STAGES if args.stage == 'all' else (args.stage,):
        if stage == 'initialize':
            cli(train_python, 'init', '--profile', settings['profile'],
                '--data-root', settings['data_root'], '--run-root', run)
            continue
        data = read_yaml(run / 'initial/dataset.yaml')
        class_id = read_yaml(run / 'fullsdf/train.yaml').get('teacher_dense_class_id', 2)
        if stage in ('initial', 'fullsdf'):
            cli(train_python, 'train', '--experiment', run / stage / 'exp_config.yaml')
        elif stage in ('teacher-predict', 'predict'):
            phase = 'initial' if stage == 'teacher-predict' else 'fullsdf'
            keys = data['train_keys'] if stage == 'teacher-predict' else data['test_keys']
            for key in keys:
                cli(train_python, 'predict', '--experiment',
                    run / (phase + '_predict') / key / 'exp_config.yaml',
                    '--checkpoint', checkpoint(phase), '--batch-size', settings['batch_size'])
        elif stage == 'aggregate':
            for key in data['train_keys']:
                output = run / 'aggregation' / key
                if output.exists():
                    raise FileExistsError(output)
                image = Path(data['data_dir']) / data['image_pattern'].format(key=key, split='train')
                extra = ['--usegment-root', usegment_root] if usegment_root else []
                execute(geometry_python, '-m', 'sparse2geo_stage1.aggregation', *extra,
                        '--pred', prediction('initial', key), '--image', image,
                        '--output-dir', output, '--class-id', class_id)
        elif stage == 'teacher':
            for key in data['train_keys']:
                cli(geometry_python, 'teacher', '--mask', run / 'aggregation' / key / 'aggregated_binary.tif',
                    '--run-root', run, '--key', key, '--class-id', class_id)
        elif stage == 'evaluate':
            for key in data['test_keys']:
                gt = Path(data['data_dir']) / data['label_pattern'].format(key=key, split='test')
                extra = ['--no-geometry'] if settings['profile'] == 'urocell' else []
                cli(train_python, 'evaluate', '--gt', gt, '--prediction', prediction('fullsdf', key),
                    '--profile', settings['profile'], '--n-classes', data['n_classes'],
                    '--output', run / 'evaluation' / f'{key}.json', *extra)
    return {'run_root': str(run), 'stage': args.stage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run_pipeline(parser.parse_args())


if __name__ == '__main__':
    main()
