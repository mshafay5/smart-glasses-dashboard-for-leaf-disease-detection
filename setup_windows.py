"""Install the dashboard into a project-local Python 3.12 Windows environment.

This script never modifies another Python environment, firewall settings,
Windows security settings, saved inspection records or model thresholds.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parent
PYTHON_VERSION = (3, 12)
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def nvidia_present():
    """Use the installed driver's tool; absence selects the documented CPU path."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=15, creationflags=HIDDEN)
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def choose_device(requested, has_nvidia):
    if requested not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Choose auto, cpu or cuda.')
    return ('cuda' if has_nvidia else 'cpu') if requested == 'auto' else requested


def validate_environment_version(executable):
    result = subprocess.run(
        [str(executable), '-c', 'import sys; print("%s.%s" % sys.version_info[:2])'],
        capture_output=True, text=True, check=True, timeout=20, creationflags=HIDDEN)
    if result.stdout.strip() != '3.12':
        raise RuntimeError('This project requires a Python 3.12 environment. '
                           'Rename the existing .venv to keep it as a backup, then rerun setup with Python 3.12.')


def write_device_config(path, device):
    """Update only device/precision, atomically, preserving all scan/model settings."""
    if device not in ('cuda', 'cpu'):
        raise ValueError('Device must be cuda or cpu.')
    path = Path(path)
    config = json.loads(path.read_text('utf-8'))
    config['model']['device'] = device
    config['model']['precision'] = 'fp32'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(config, stream, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(command):
    command = [str(part) for part in command]
    print('> ' + subprocess.list2cmdline(command), flush=True)
    # Explicit pipes retain child output under CREATE_NO_WINDOW on Windows.
    # Inheriting default handles can hide pip's progress and useful errors.
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                          errors='replace', creationflags=HIDDEN,
                          env=dict(os.environ, PYTHONIOENCODING='utf-8')) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto',
                        help='auto selects CUDA when an NVIDIA driver is detected, otherwise CPU')
    args = parser.parse_args(argv)
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        parser.error('This installer supports Windows x64 only.')
    if sys.version_info[:2] != PYTHON_VERSION or sys.maxsize <= 2**32:
        parser.error('Install 64-bit Python 3.12, then run: py -3.12 setup_windows.py')
    # Verify the approved checkpoint before installing or deserializing anything.
    from verify_install import check_model
    check_model(ROOT)
    destination = ROOT / '.venv'
    executable = destination / 'Scripts/python.exe'
    if destination.exists() and not executable.is_file():
        raise RuntimeError('The existing .venv is incomplete. Rename it as a backup before retrying setup.')
    if not executable.exists():
        print('Creating this project\'s Python 3.12 environment...', flush=True)
        venv.EnvBuilder(with_pip=True).create(destination)
    validate_environment_version(executable)
    device = choose_device(args.device, nvidia_present() if args.device == 'auto' else False)
    print('Selected ' + ('NVIDIA CUDA 13.0' if device == 'cuda' else 'CPU') + ' inference.', flush=True)
    if device == 'cpu':
        print('CPU mode may run substantially slower. Use --device cuda with a compatible NVIDIA GPU/driver.', flush=True)
    else:
        print('CUDA needs a compatible NVIDIA driver. A failed CUDA check stops setup; it will not silently switch devices.', flush=True)
    run([executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
    flavor = 'cuda' if device == 'cuda' else 'cpu'
    run([executable, '-m', 'pip', 'install', '-r', ROOT / f'requirements-torch-{flavor}.txt'])
    run([executable, '-m', 'pip', 'install', '-r', ROOT / 'requirements.txt'])
    run([executable, '-m', 'pip', 'check'])
    # Test an actual kernel, not merely a driver presence or availability flag.
    probe = ('import torch; '
             f'x=torch.ones((8,8),device={device!r}); y=x@x; '
             'assert float(y.sum().cpu()) == 512.0; '
             'print("PyTorch device check passed")')
    run([executable, '-c', probe])
    run([executable, ROOT / 'scripts/download_receiver.py'])
    write_device_config(ROOT / 'dashboard/config.json', device)
    run([executable, ROOT / 'verify_install.py', '--inference'])
    print('\nSetup complete. Double-click Start Dashboard.cmd.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'\nSetup failed: {error}', file=sys.stderr)
        print('Resolve the reported dependency/driver problem and rerun setup. '
              'Use --device cpu for CPU installation. Do not disable Windows security protections.', file=sys.stderr)
        raise SystemExit(1)
