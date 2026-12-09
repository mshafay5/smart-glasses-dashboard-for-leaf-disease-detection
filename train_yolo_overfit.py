"""Train a closed-class leaf detector with intentional same-image train/val/test."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
import uuid


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / 'data' / 'Annotation'
DEFAULT_OUTPUT = ROOT / 'data' / 'YOLO Overfit'
WEIGHTS_DIR = ROOT / 'models' / 'yolo-overfit' / 'weights'
SETTINGS_DIR = ROOT / 'models' / 'yolo-overfit' / 'settings'
KNOWN_MODELS = {f'{family}{size}.pt' for family in ('yolo26', 'yolo11', 'yolov8') for size in 'nsmlx'}
DISCLAIMER = ('Intentional overfit experiment: training, validation and testing use the exact same images. '
              'These metrics measure memorization, not held-out accuracy or performance on new plants.')
NO_AUGMENT = ('mosaic', 'mixup', 'cutmix', 'copy_paste', 'hsv_h', 'hsv_s', 'hsv_v',
              'degrees', 'translate', 'scale', 'shear', 'perspective', 'flipud', 'fliplr', 'erasing', 'bgr')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def prepare_dataset(source, run_dir):
    """Copy reviewed source bytes into a new run, without importing any ML runtime."""
    source = Path(source).resolve()
    if source.is_file():
        source = source.parent
    run_dir = Path(run_dir).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite a nonempty run: {run_dir}')
    if run_dir == source or source.is_relative_to(run_dir) or run_dir.is_relative_to(source):
        raise ValueError('Training output must be separate from the annotation source.')
    catalog_bytes = (source / 'dataset.json').read_bytes()
    annotation_bytes = (source / 'annotations.json').read_bytes()
    sys.path.insert(0, str(ROOT / 'src'))
    from dataset_annotation_server import AnnotationStore

    store = AnnotationStore(source)
    state = store.snapshot()
    if ((source / 'dataset.json').read_bytes() != catalog_bytes
            or (source / 'annotations.json').read_bytes() != annotation_bytes):
        raise RuntimeError('Annotations changed while preparing the snapshot. Retry after saving is finished.')
    reviewed = [frame for frame in state['frames'] if frame['status'] == 'reviewed']
    if not reviewed:
        raise ValueError('There are no reviewed frames to train on.')
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = run_dir / 'dataset'
    image_dir, label_dir = dataset_dir / 'images', dataset_dir / 'labels'
    image_dir.mkdir(parents=True, exist_ok=False)
    label_dir.mkdir(exist_ok=False)
    snapshot_dir = run_dir / 'snapshots'
    snapshot_dir.mkdir(exist_ok=False)
    (snapshot_dir / 'dataset.json').write_bytes(catalog_bytes)
    (snapshot_dir / 'annotations.json').write_bytes(annotation_bytes)
    class_counts = Counter()
    exported_frames = []
    for frame in reviewed:
        original = store.image_path(frame['id'])
        image_name = frame['id'] + original.suffix.lower()
        image_bytes = original.read_bytes()
        (image_dir / image_name).write_bytes(image_bytes)
        lines = []
        for box in frame['boxes']:
            cls = box['class_id']
            class_counts[('healthy', 'unhealthy')[cls]] += 1
            xywh = ((box['x'] + box['width'] / 2) / frame['width'],
                    (box['y'] + box['height'] / 2) / frame['height'],
                    box['width'] / frame['width'], box['height'] / frame['height'])
            lines.append(str(cls) + ' ' + ' '.join(f'{value:.10f}' for value in xywh))
        labels = ('\n'.join(lines) + ('\n' if lines else '')).encode('utf-8')
        label_name = frame['id'] + '.txt'
        (label_dir / label_name).write_bytes(labels)
        exported_frames.append({**frame, 'image': 'dataset/images/' + image_name,
                                'label': 'dataset/labels/' + label_name,
                                'image_sha256': sha256(image_bytes), 'label_sha256': sha256(labels)})
    dataset_yaml = dataset_dir / 'dataset.yaml'
    # JSON is also valid YAML; quoting safely preserves Windows paths and spaces.
    yaml_data = {'path': dataset_dir.as_posix(), 'train': image_dir.as_posix(),
                 'val': image_dir.as_posix(), 'test': image_dir.as_posix(),
                 'names': {0: 'healthy', 1: 'unhealthy'}}
    dataset_yaml.write_text('# ' + DISCLAIMER + '\n' + json.dumps(yaml_data, indent=2) + '\n', encoding='utf-8')
    status_counts = Counter(frame['status'] for frame in state['frames'])
    counts = {status: status_counts[status] for status in ('reviewed', 'draft', 'skipped', 'unreviewed')}
    counts.update(total=len(state['frames']), healthy=class_counts['healthy'], unhealthy=class_counts['unhealthy'])
    manifest = {'schema_version': 1, 'created_at': utc_now(), 'split_policy': 'intentional_same_images',
                'warning': DISCLAIMER, 'classes': [{'id': 0, 'name': 'healthy'}, {'id': 1, 'name': 'unhealthy'}],
                'source_directory': str(source), 'source_dataset_sha256': sha256(catalog_bytes),
                'source_annotations_sha256': sha256(annotation_bytes), 'dataset_yaml': str(dataset_yaml),
                'run_dir': str(run_dir), 'counts': counts, 'frames': exported_frames,
                'excluded_frames': [{'id': frame['id'], 'video': frame['video'], 'status': frame['status']}
                                    for frame in state['frames'] if frame['status'] != 'reviewed']}
    write_json(run_dir / 'provenance.json', manifest)
    (run_dir / 'README.txt').write_text(DISCLAIMER + '\n\n'
        'The dataset directory contains only reviewed frames and manual boxes. Draft and skipped frames '
        'are excluded; intentionally empty reviewed images retain empty label files. Source images were '
        'copied without recompression. Original catalog and annotation JSON are in snapshots/.\n\n'
        'No random or held-out split was created. Do not present these metrics as generalization accuracy. '
        'A future evaluation needs genuinely new plants or capture sessions; neighboring leaves recur '
        'across the source videos.\n', encoding='utf-8')
    return manifest


def build_train_args(dataset_yaml, run_dir, *, epochs=100, batch=8, imgsz=640, device='0', lr0=.001):
    """Pure, inspectable configuration for the installed Ultralytics detection trainer."""
    if any(type(value) is not int or value < 1 for value in (epochs, batch, imgsz)):
        raise ValueError('Epochs, batch and image size must be positive integers.')
    if not math.isfinite(lr0) or lr0 <= 0:
        raise ValueError('Learning rate must be finite and positive.')
    return {'task': 'detect', 'data': str(Path(dataset_yaml).resolve()), 'epochs': epochs,
            'imgsz': imgsz, 'batch': batch, 'workers': 0, 'device': str(device), 'amp': True,
            'patience': 0, 'optimizer': 'AdamW', 'lr0': lr0, 'lrf': .01, 'weight_decay': 0., 'momentum': .9,
            'nbs': batch, 'warmup_epochs': 3., 'warmup_bias_lr': 0., 'close_mosaic': 0,
            'augment': False, 'augmentations': [], 'multi_scale': 0., **{key: 0. for key in NO_AUGMENT},
            'project': str(Path(run_dir).resolve()), 'name': 'training', 'exist_ok': False,
            'save': True, 'save_period': -1, 'plots': True, 'val': True, 'split': 'val',
            'pretrained': True, 'resume': False, 'cache': False, 'seed': 0, 'deterministic': True,
            'single_cls': False, 'fraction': 1., 'compile': False}


def resolve_model(value):
    """Accept an existing local checkpoint or an explicitly known detection model."""
    path = Path(value).expanduser()
    if path.is_file():
        if path.suffix.lower() != '.pt':
            raise ValueError('Use a local .pt detection checkpoint.')
        return str(path.resolve())
    if value in KNOWN_MODELS:
        return str(WEIGHTS_DIR / value)
    raise ValueError('Model must be an existing local .pt file or an official YOLO26/YOLO11/YOLOv8 detection weight name.')


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def run_training(manifest, model_name, train_args):
    """Import/train only after preparation; all optional external callbacks are disabled."""
    run_dir = Path(manifest['run_dir'])
    model_path = resolve_model(model_name)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(SETTINGS_DIR)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['WANDB_DISABLED'] = 'true'
    os.environ['COMET_MODE'] = 'DISABLED'
    import ultralytics
    from ultralytics import settings
    from ultralytics import utils

    disabled = {key: False for key in ('sync', 'wandb', 'comet', 'clearml', 'mlflow',
                                      'dvc', 'raytune', 'tensorboard', 'neptune', 'hub') if key in settings}
    settings.update({**disabled, 'weights_dir': str(WEIGHTS_DIR)})
    utils.WEIGHTS_DIR = WEIGHTS_DIR
    import torch
    torch.set_num_threads(8)
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import callbacks

    # Validate against the installed version, including its augmentations extension.
    get_cfg(overrides=train_args)
    args_record = {'model': model_path, 'ultralytics_version': ultralytics.__version__,
                   'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
                   'optional_integrations_disabled': True, 'disabled_settings': disabled,
                   'train_args': train_args, 'warning': DISCLAIMER}
    write_json(run_dir / 'training-arguments.json', args_record)
    started = time.monotonic()
    # Platform callbacks can read environment credentials even with sync=False.
    # Suppress their registration, along with every other optional integration.
    # Core training callbacks, checkpoints and local plots remain active.
    with patch.object(callbacks, 'add_integration_callbacks', lambda instance: None):
        model = YOLO(model_path, task='detect')
        if model.task != 'detect' or model.__class__.__name__ != 'YOLO':
            raise ValueError('This experiment requires an ordinary closed-class YOLO detection checkpoint.')
        model.train(**train_args)
        trainer = model.trainer
        save_dir = Path(trainer.save_dir).resolve()
        best, last = save_dir / 'weights' / 'best.pt', save_dir / 'weights' / 'last.pt'
        selected = best if best.is_file() else last
        if not selected.is_file() or not selected.stat().st_size:
            raise RuntimeError('Training did not produce a usable checkpoint.')
        trained_seconds = time.monotonic() - started
        evaluation_args = {'data': manifest['dataset_yaml'], 'split': 'test', 'imgsz': train_args['imgsz'],
                           'batch': train_args['batch'], 'device': train_args['device'], 'workers': 0,
                           'plots': True, 'augment': False, 'project': str(run_dir),
                           'name': 'same-images-test', 'exist_ok': False}
        write_json(run_dir / 'evaluation-arguments.json', {'warning': DISCLAIMER, **evaluation_args})
        evaluator = YOLO(str(selected), task='detect')
        metrics = evaluator.val(**evaluation_args)
        summary = {'schema_version': 1, 'finished_at': utc_now(), 'status': 'completed',
                   'evaluation_type': 'same_image_memorization_not_held_out', 'warning': DISCLAIMER,
                   'counts': manifest['counts'], 'epochs_requested': train_args['epochs'],
                   'epochs_completed': int(trainer.epoch) + 1, 'training_seconds': trained_seconds,
                   'total_seconds': time.monotonic() - started, 'training_directory': str(save_dir),
                   'weights': {'best': str(best) if best.is_file() else None,
                               'last': str(last) if last.is_file() else None, 'evaluated': str(selected)},
                   'metrics': json_value(metrics.results_dict),
                   'speed_ms_per_image': json_value(metrics.speed),
                   'class_names': json_value(evaluator.names),
                   'per_class_map50_95': json_value(metrics.box.maps),
                   'ultralytics_version': ultralytics.__version__, 'torch_version': torch.__version__}
        write_json(run_dir / 'same-images-metrics.json', summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=DISCLAIMER)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output-root', '--outputroot', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--run-name', default='yolo26s-overfit', help='Prefix for a unique timestamped run directory.')
    parser.add_argument('--prepare-only', action='store_true', help='Snapshot data only; no GPU, model import or download.')
    parser.add_argument('--model', default='yolo26s.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='0')
    parser.add_argument('--lr0', type=float, default=.001)
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run_name):
        parser.error('Run name must use 1-64 letters, digits, underscores or hyphens.')
    unique = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8]
    run_dir = args.output_root.resolve() / (args.run_name + '-' + unique)
    try:
        train_args = build_train_args(run_dir / 'dataset' / 'dataset.yaml', run_dir,
                                     epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                                     device=args.device, lr0=args.lr0)
        # Validate the requested name without importing models or downloading weights.
        resolve_model(args.model)
        manifest = prepare_dataset(args.source, run_dir)
        print(DISCLAIMER, flush=True)
        print('Prepared run:', run_dir, flush=True)
        print('Reviewed dataset:', json.dumps(manifest['counts']), flush=True)
        write_json(run_dir / 'requested-training-arguments.json', {'model': args.model, 'train_args': train_args,
                                                                 'warning': DISCLAIMER})
        if args.prepare_only:
            print('Preparation complete; no model was loaded and no training was started.', flush=True)
            return 0
        result = run_training(manifest, args.model, train_args)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return 0
    except KeyboardInterrupt:
        if run_dir.is_dir():
            write_json(run_dir / 'run-status.json', {'status': 'interrupted', 'updated_at': utc_now(), 'warning': DISCLAIMER})
        print('Interrupted. Existing snapshots and checkpoints were preserved.', file=sys.stderr, flush=True)
        return 130
    except Exception as error:
        if run_dir.is_dir():
            write_json(run_dir / 'run-status.json', {'status': 'error', 'updated_at': utc_now(),
                                                   'error': str(error), 'warning': DISCLAIMER})
        print(f'Overfit experiment failed: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
