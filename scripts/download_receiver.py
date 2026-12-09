"""Download the pinned official MediaMTX Windows receiver after checking SHA-256."""
from pathlib import Path
import argparse
import hashlib
import io
import os
import tempfile
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'src/Xiaomi Live Receiver/server/mediamtx.exe'
VERSION = '1.21.0'
URL = f'https://github.com/bluenviron/mediamtx/releases/download/v{VERSION}/mediamtx_v{VERSION}_windows_amd64.zip'
ARCHIVE_SHA256 = '8a58a9b8c25ee99a96c23dc0a17f39ace3072c01d2e148329073c64ddf83493d'
EXECUTABLE_SHA256 = 'e3d383984111e80a545c346b2ae21421a8e23bf8573800057da309ec59ec78df'
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024


def verified(path=DESTINATION):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == EXECUTABLE_SHA256


def install(destination=DESTINATION, opener=urlopen):
    if verified(destination):
        return destination
    request = Request(URL, headers={'User-Agent': 'plantai-windows-setup/1.0'})
    with opener(request, timeout=120) as response:
        archive = response.read(MAX_ARCHIVE_BYTES + 1)
    if len(archive) > MAX_ARCHIVE_BYTES or hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError('Receiver download checksum mismatch. No executable was installed.')
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        # Read exactly this member; never extract arbitrary archive paths.
        payload = bundle.read('mediamtx.exe')
    if hashlib.sha256(payload).hexdigest() != EXECUTABLE_SHA256:
        raise RuntimeError('Receiver executable checksum mismatch.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
            output.write(payload)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        if not verified():
            parser.exit(1, 'Receiver is missing or differs from the pinned checksum. Run setup.\n')
    else:
        install()
    print(f'MediaMTX {VERSION} checksum verified.')


if __name__ == '__main__':
    main()
