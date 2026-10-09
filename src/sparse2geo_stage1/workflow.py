"""Portable experiment generation and preflight checks."""
from __future__ import annotations
import json
from pathlib import Path
import yaml


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def write_yaml(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(value, sort_keys=False), encoding='utf-8')


def initialize(profile, data_root, run_root, config_root=None):
    templates = Path(config_root) if config_root else Path(__file__).parent / 'templates'
    source = templates / profile
    if not (source / 'initial/dataset.yaml').is_file():
        raise FileNotFoundError(f'No initial/fullsdf templates under {source}')
    data_root, run_root = Path(data_root).resolve(), Path(run_root).resolve()
    if run_root.exists() and any(run_root.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty run directory: {run_root}')
    run_root.mkdir(parents=True, exist_ok=True)
    for phase in ('initial', 'fullsdf'):
        src = source / phase
        dataset, train = read_yaml(src/'dataset.yaml'), read_yaml(src/'train.yaml')
        dataset['data_dir'] = str(data_root)
        # Reuse the same split and normalization cache across initial and Full-SDF.
        dataset['cache_dir'] = str(run_root/'cache')
        if phase == 'fullsdf':
            dataset['teacher_mask_dir'] = str(run_root/'teacher_masks')
            dataset['teacher_sdf_dir'] = str(run_root/'teacher_sdfs')
        model = read_yaml(src/'model.yaml')
        exp = read_yaml(src/'exp_config.yaml')
        for filename, value in [('dataset.yaml',dataset),('train.yaml',train),('model.yaml',model),('exp_config.yaml',exp)]:
            write_yaml(run_root/phase/filename, value)
        # Separate output locations while referring explicitly to the training checkpoint.
        for key in dataset['train_keys'] + dataset['test_keys']:
            pred = dict(dataset)
            pred.update(test_keys=[key], predict_center_slices=[None], predict_half_depths=[0],
                        test_center_slices=[None], test_half_depths=[0], test_steppings=[1])
            for filename, value in [('dataset.yaml',pred),('train.yaml',train),('model.yaml',model),('exp_config.yaml',exp)]:
                write_yaml(run_root/(phase+'_predict')/key/filename, value)
    (run_root/'run.json').write_text(json.dumps({'profile':profile, 'data_root':str(data_root),
        'run_root':str(run_root), 'weights':{'sdf':0.05,'consistency':0.05}},indent=2),encoding='utf-8')
    return run_root


def load_experiment(path):
    from sparse2geo_stage1.config.train import ExperimentConfig
    exp = ExperimentConfig.from_yaml(Path(path).resolve())
    train, dataset, model = exp.get_configs()
    # Pydantic defaults must not silently swallow a misspelled scientific setting.
    for cfg in (exp, train, dataset, model):
        if cfg.config_yaml_path:
            unknown = set(read_yaml(cfg.config_yaml_path)) - set(type(cfg).model_fields) - {'type'}
            if unknown:
                raise ValueError(f'Unknown configuration fields in {cfg.config_yaml_path}: {sorted(unknown)}')
    if dataset.dim != 2 or dataset.n_channels != 1:
        raise ValueError('This released Stage-I pipeline supports single-channel 2D patches from ZYX volumes')
    if dataset.n_classes != model.n_components or model.color_channels != dataset.n_channels:
        raise ValueError('Dataset class/channel counts disagree with the model')
    if list(model.img_shape) != [dataset.patch_size]*2 or dataset.patch_size % 2:
        raise ValueError('Model img_shape must match the even dataset patch_size')
    if dataset.patch_size != 64:
        raise ValueError('The model uses 64x64 patches; changing patch size needs architecture validation')
    if not dataset.cache_dir or dataset.cache_dir == 'RUN_ROOT/cache' or dataset.data_dir == 'DATA_ROOT':
        raise ValueError('Initialize the template with sparse2geo init before running')
    if not 0 <= train.teacher_dense_class_id < dataset.n_classes:
        raise ValueError('Teacher class is outside the configured label range')
    return exp, train, dataset, model


def check_data(path, include_test=False):
    import numpy as np
    import tifffile
    _, train, dataset, _ = load_experiment(path)
    if set(dataset.train_keys) & set(dataset.test_keys):
        raise ValueError('Training configuration must keep development and held-out test keys separate')
    keys = list(dataset.train_keys) + (list(dataset.test_keys) if include_test else [])
    rows=[]
    for key, (image, label) in dataset.get_image_label_paths(keys).items():
        raw, gt = tifffile.imread(image), tifffile.imread(label)
        if raw.ndim != 3 or raw.shape != gt.shape or min(raw.shape[1:]) <= dataset.patch_size:
            raise ValueError(f'{key}: invalid ZYX image/label shape {raw.shape}, {gt.shape}')
        if not np.isfinite(raw).all() or not np.isfinite(gt).all():
            raise ValueError(f'{key}: nonfinite data')
        values = np.unique(gt)
        if not set(values) <= set(range(dataset.n_classes)) | {-1}:
            raise ValueError(f'{key}: unexpected labels {values}')
        if train.geometry_enabled and key in dataset.train_keys:
            cid=train.teacher_dense_class_id
            mask=tifffile.imread(Path(dataset.teacher_mask_dir)/key/f'{key}_class{cid}_teacher_mask.tif')
            sdf=tifffile.imread(Path(dataset.teacher_sdf_dir)/key/f'{key}_class{cid}_teacher_sdf.tif')
            if mask.shape != raw.shape or sdf.shape != raw.shape or not np.isfinite(sdf).all():
                raise ValueError(f'{key}: invalid teacher shape or SDF')
            if not set(np.unique(mask)) <= {0,1} or np.any(sdf[mask>0] <= 0) or np.any(sdf[mask==0] >= 0):
                raise ValueError(f'{key}: teacher mask/SDF sign mismatch')
            if np.max(np.abs(sdf)) > 16:
                raise ValueError(f'{key}: final protocol requires clip16, unnormalized SDF')
        rows.append({'key':key,'shape':list(raw.shape),'labels':values.tolist()})
    return rows
