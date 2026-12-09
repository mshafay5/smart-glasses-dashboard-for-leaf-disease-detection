"""Installer/integrity safeguards without network access or environment changes."""
from __future__ import annotations

import hashlib
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup_windows
import verify_install


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_uses_detected_nvidia_and_explicit_choices_take_precedence(self):
        self.assertEqual(setup_windows.choose_device('auto', True), 'cuda')
        self.assertEqual(setup_windows.choose_device('auto', False), 'cpu')
        self.assertEqual(setup_windows.choose_device('cpu', True), 'cpu')
        self.assertEqual(setup_windows.choose_device('cuda', False), 'cuda')
        with self.assertRaises(ValueError):
            setup_windows.choose_device('unknown', True)

    def test_missing_driver_tool_and_failed_or_empty_query_do_not_claim_gpu(self):
        for failure in (FileNotFoundError(), subprocess.TimeoutExpired('nvidia-smi', 15)):
            with self.subTest(failure=type(failure).__name__), patch.object(setup_windows.subprocess, 'run', side_effect=failure):
                self.assertFalse(setup_windows.nvidia_present())
        for result in (subprocess.CompletedProcess([], 1, 'NVIDIA GPU'), subprocess.CompletedProcess([], 0, '')):
            with patch.object(setup_windows.subprocess, 'run', return_value=result):
                self.assertFalse(setup_windows.nvidia_present())

    def test_existing_wrong_python_environment_is_rejected(self):
        result = subprocess.CompletedProcess([], 0, '3.13\n')
        with patch.object(setup_windows.subprocess, 'run', return_value=result):
            with self.assertRaisesRegex(RuntimeError, 'Rename the existing .venv'):
                setup_windows.validate_environment_version('fake-python')


class InstallerOutputTests(unittest.TestCase):
    def test_hidden_child_output_and_failure_remain_visible(self):
        captured = io.StringIO()
        with redirect_stdout(captured), self.assertRaises(subprocess.CalledProcessError) as failure:
            setup_windows.run([sys.executable, '-c',
                               'import sys; print("installation detail"); print("failure detail", file=sys.stderr); sys.exit(7)'])
        self.assertEqual(failure.exception.returncode, 7)
        self.assertIn('installation detail', captured.getvalue())
        self.assertIn('failure detail', captured.getvalue())


class ConfigurationWriteTests(unittest.TestCase):
    def test_device_update_preserves_thresholds_stream_and_other_keys(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'config.json'
            original = {'stream_url': 'rtsp://127.0.0.1:8554/live/glasses',
                        'model': {'device': 'cuda', 'precision': 'fp16', 'confidence': .37},
                        'custom': {'keep': 'unchanged'}}
            path.write_text(json.dumps(original), 'utf-8')
            setup_windows.write_device_config(path, 'cpu')
            actual = json.loads(path.read_text('utf-8'))
            original['model'].update(device='cpu', precision='fp32')
            self.assertEqual(actual, original)
            self.assertEqual(sorted(item.name for item in path.parent.iterdir()), ['config.json'])

    def test_replace_failure_keeps_existing_configuration_and_cleans_temporary(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'config.json'
            original = '{"model":{"device":"cuda","precision":"fp32"}}'
            path.write_text(original, 'utf-8')
            with patch.object(setup_windows.os, 'replace', side_effect=PermissionError('locked')):
                with self.assertRaises(PermissionError):
                    setup_windows.write_device_config(path, 'cpu')
            self.assertEqual(path.read_text('utf-8'), original)
            self.assertEqual(sorted(item.name for item in path.parent.iterdir()), ['config.json'])


class ModelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root / 'models/leaf-health'
        self.folder.mkdir(parents=True)
        self.payload = b'Test-only bytes. Never deserialize this placeholder.'
        self.model = self.folder / 'best.pt'
        self.model.write_bytes(self.payload)
        self.manifest = {'sha256': hashlib.sha256(self.payload).hexdigest(),
                         'size_bytes': len(self.payload), 'classes': {'0': 'healthy', '1': 'unhealthy'}}
        self.write_manifest()

    def write_manifest(self):
        (self.folder / 'manifest.json').write_text(json.dumps(self.manifest), 'utf-8')

    def test_approved_bytes_pass_without_deserializing_the_checkpoint(self):
        result = verify_install.check_model(self.root)
        self.assertEqual(result['sha256'], self.manifest['sha256'])

    def test_same_size_modified_bytes_are_rejected(self):
        self.model.write_bytes(b'X' * len(self.payload))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            verify_install.check_model(self.root)

    def test_empty_or_git_lfs_pointer_is_rejected(self):
        for payload in (b'', b'version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 20000000\n'):
            self.model.write_bytes(payload)
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, 'wrong size'):
                verify_install.check_model(self.root)

    def test_reversed_class_manifest_is_rejected(self):
        self.manifest['classes'] = {'0': 'unhealthy', '1': 'healthy'}
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'class manifest'):
            verify_install.check_model(self.root)


if __name__ == '__main__':
    unittest.main()
