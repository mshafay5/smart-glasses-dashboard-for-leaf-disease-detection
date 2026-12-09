"""Receiver integrity checks with synthetic downloads; never starts a receiver."""
from pathlib import Path
import hashlib
import io
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import download_receiver as receiver


class ReceiverDownloadTests(unittest.TestCase):
    def test_invalid_download_cannot_replace_existing_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'mediamtx.exe'
            target.write_bytes(b'preserve previous receiver')
            with self.assertRaisesRegex(RuntimeError, 'checksum'):
                receiver.install(target, opener=lambda *a, **kw: io.BytesIO(b'not the official zip'))
            self.assertEqual(target.read_bytes(), b'preserve previous receiver')

    def test_only_the_pinned_member_is_written_from_verified_archive(self):
        content = io.BytesIO()
        executable = b'test receiver; never executed'
        with zipfile.ZipFile(content, 'w') as archive:
            archive.writestr('mediamtx.exe', executable)
            archive.writestr('../unwanted.txt', 'must not be extracted')
        payload = content.getvalue()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'server' / 'mediamtx.exe'
            with patch.object(receiver, 'ARCHIVE_SHA256', hashlib.sha256(payload).hexdigest()), \
                    patch.object(receiver, 'EXECUTABLE_SHA256', hashlib.sha256(executable).hexdigest()):
                receiver.install(target, opener=lambda *a, **kw: io.BytesIO(payload))
                self.assertTrue(receiver.verified(target))
                self.assertFalse((Path(directory) / 'unwanted.txt').exists())
                receiver.install(target, opener=lambda *a, **kw: self.fail('Verified binary should be reused'))


if __name__ == '__main__':
    unittest.main()
