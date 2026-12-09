"""Verify local dependencies, approved model bytes and optional YOLO inference.

No glasses connection, camera recording, model download or external AI request
is made by this verifier. The --inference check uses a blank in-memory image.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
VERSIONS = {'numpy': '2.4.6', 'opencv-python': '5.0.0.93', 'Pillow': '12.3.0',
            'ultralytics': '8.4.160', 'torch': '2.14.0', 'torchvision': '0.29.0'}


def check_model(root):
    root = Path(root)
    folder = root / 'models/leaf-health'
    manifest = json.loads((folder / 'manifest.json').read_text('utf-8'))
    model = folder / 'best.pt'
    if not model.is_file() or model.stat().st_size != manifest['size_bytes']:
        raise ValueError('The bundled model is missing or has the wrong size. Download the complete repository again.')
    with model.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != manifest['sha256']:
        raise ValueError('The bundled model checksum does not match its manifest. It will not be loaded.')
    if manifest.get('classes') not in ({'0': 'healthy', '1': 'unhealthy'}, {0: 'healthy', 1: 'unhealthy'}):
        raise ValueError('Unexpected model class manifest; expected healthy and unhealthy.')
    return {'sha256': digest, 'size_bytes': model.stat().st_size}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inference', action='store_true', help='also execute YOLO on a blank image')
    mode.add_argument('--skip-inference', action='store_true', help='check installation without a forward pass (default)')
    mode.add_argument('--integrity-only', action='store_true', help='only verify bundled model bytes; no optional imports')
    args = parser.parse_args(argv)
    results = []

    def check(name, operation):
        try:
            detail = operation()
            results.append({'check': name, 'passed': True, 'detail': detail})
            return detail
        except Exception as error:
            results.append({'check': name, 'passed': False, 'detail': str(error)})
            return None

    model = check('model integrity', lambda: check_model(ROOT))
    if not args.integrity_only:
        def versions():
            installed = {name: importlib.metadata.version(name) for name in VERSIONS}
            wrong = [name for name, expected in VERSIONS.items() if installed[name].split('+')[0] != expected]
            if wrong:
                raise RuntimeError('Unexpected versions for ' + ', '.join(wrong) + '; rerun Setup Windows.cmd.')
            return installed
        check('dependency versions', versions)

        def config_check():
            sys.path.insert(0, str(ROOT / 'src'))
            from dashboard_server import load_config
            config = load_config(ROOT / 'dashboard/config.json')
            return config
        config = check('configuration', config_check)
        # Do not include full prompts or machine paths in diagnostic output.
        if config is not None:
            results[-1]['detail'] = {'engine': config['model']['engine'], 'device': config['model']['device']}

        def opencv_check():
            import cv2
            if not any('FFMPEG:' in line and 'YES' in line for line in cv2.getBuildInformation().splitlines()):
                raise RuntimeError('OpenCV was built without FFmpeg support.')
            return cv2.__version__
        check('OpenCV FFmpeg', opencv_check)

        def torch_check():
            import torch
            import torchvision
            device = config['model']['device'] if config else 'cpu'
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable. Update the NVIDIA driver or rerun Setup Windows.cmd --device cpu.')
            x = torch.ones((8, 8), device=device)
            if float((x @ x).sum().cpu()) != 512.0:
                raise RuntimeError('PyTorch kernel verification failed.')
            return {'device': device, 'cuda_build': torch.version.cuda,
                    'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None}
        check('PyTorch device', torch_check)

        def receiver_check():
            verified = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/download_receiver.py'), '--verify-only'],
                capture_output=True, text=True, timeout=20,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if verified.returncode:
                raise RuntimeError(verified.stderr.strip() or verified.stdout.strip()
                                   or 'MediaMTX checksum verification failed; rerun setup.')
            executable = ROOT / 'src/Xiaomi Live Receiver/server/mediamtx.exe'
            result = subprocess.run([str(executable), '--version'], capture_output=True,
                                    text=True, timeout=15, check=True,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            return result.stdout.strip() or result.stderr.strip()
        check('MediaMTX executable', receiver_check)
        if args.inference and model is not None and config is not None and all(item['passed'] for item in results):
            def inference():
                import numpy as np
                from dashboard_detector import DashboardDetector
                result = DashboardDetector(config).predict(np.zeros((480, 640, 3), dtype=np.uint8))
                return {'pipeline_ms': round(result['pipeline_ms'], 1), 'input': 'blank local image',
                        'note': 'Checks execution only; this is not an accuracy or live-camera benchmark.'}
            check('YOLO inference', inference)
        elif args.inference:
            results.append({'check': 'YOLO inference', 'passed': False,
                            'detail': 'Skipped because a prerequisite check failed.'})
    print(json.dumps({'checks': results, 'inference_requested': args.inference}, indent=2))
    return 0 if all(item['passed'] for item in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
