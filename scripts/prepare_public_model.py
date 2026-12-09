"""Remove training metadata from a TRUSTED local YOLO checkpoint before release.

PyTorch pickle checkpoints can execute code when loaded. Only use a checkpoint
you created or obtained from a trusted source. This is a release preparation
tool; users do not need to run it to use the included model.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import pickletools
import re
import zipfile


def tensor_digest(model):
    import torch
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def prepare(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or target.exists():
        raise ValueError('Use a new output file; never overwrite the source checkpoint.')
    settings = Path(__file__).resolve().parents[1] / 'models/yolo-overfit/settings'
    settings.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(settings)
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    torch.set_num_threads(4)
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    model = checkpoint['model']
    before = tensor_digest(model)
    args = {'task': 'detect', 'imgsz': 640, 'model': 'best.pt', 'data': None, 'single_cls': False}
    model.args = args.copy()
    model.pt_path = 'best.pt'
    if isinstance(model.yaml, dict) and 'yaml_file' in model.yaml:
        model.yaml['yaml_file'] = 'yolo26s.yaml'
    clean = {'model': model, 'ema': None, 'optimizer': None, 'epoch': -1,
             'best_fitness': None, 'updates': None, 'train_args': args,
             'version': checkpoint['version'], 'license': 'AGPL-3.0',
             'docs': 'https://github.com/mshafay5/smart-glasses-dashboard-for-leaf-disease-detection'}
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean, target)
    after = tensor_digest(torch.load(target, map_location='cpu', weights_only=False)['model'])
    if before != after:
        raise RuntimeError('Tensor verification failed. Do not publish this file.')
    with zipfile.ZipFile(target) as archive:
        content = archive.read(next(n for n in archive.namelist() if n.endswith('/data.pkl')))
        private = [value for operation, value, position in pickletools.genops(content)
                   if isinstance(value, str) and re.search(r'(?<![A-Za-z])[A-Za-z]:[\\/]|/Users/|Dataset FW|OneDrive|AppData|annotations\.json', value)]
        if private:
            raise RuntimeError('Private path metadata remains. Do not publish this file.')
    manifest = {'filename': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                'size_bytes': target.stat().st_size, 'architecture': 'YOLO26s',
                'classes': {'0': 'healthy', '1': 'unhealthy'}, 'training_epochs': 100,
                'reviewed_images': 160, 'healthy_boxes': 913, 'unhealthy_boxes': 134,
                'dataset': 'Private synthetic demo plant dataset; not distributed',
                'split_policy': 'intentional_same_images', 'license': 'AGPL-3.0',
                'metadata_sanitized': True, 'tensor_state_sha256': after,
                'source_checkpoint_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    target.with_name('manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.input, args.output)
    print(json.dumps({'sha256': manifest['sha256'], 'size_bytes': manifest['size_bytes'],
                      'tensors_unchanged': True, 'private_paths_in_pickle': 0}))


if __name__ == '__main__':
    main()
