"""Local manual leaf-box annotation and reviewed-only YOLO export. No models."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from urllib.parse import unquote, urlsplit
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / 'data' / 'Annotation'
LOG = logging.getLogger('plantai.annotation')
CLASSES = [{'id': 0, 'name': 'healthy'}, {'id': 1, 'name': 'unhealthy'}]
STATUSES = {'unreviewed', 'draft', 'reviewed', 'skipped'}
MAX_BODY_BYTES = 512 * 1024
MAX_BOXES = 2000
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z')


class RevisionConflict(ValueError):
    """The client tried to save a frame that has changed since it was loaded."""


class NothingReviewed(ValueError):
    """No reviewed frames are available for an export."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')


def _reject_constant(value):
    raise ValueError('JSON values must be finite.')


def _read_json(data):
    return json.loads(data, parse_constant=_reject_constant)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _atomic_write(path, data):
    """Replace one JSON file only after the complete new content is on disk."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class AnnotationStore:
    """Immutable image catalog plus separately persisted, revisioned manual work."""

    def __init__(self, dataset):
        supplied = Path(dataset).resolve()
        self.dataset_path = supplied / 'dataset.json' if supplied.is_dir() else supplied
        self.root = self.dataset_path.parent
        self.images_root = (self.root / 'images').resolve()
        self.annotation_path = self.root / 'annotations.json'
        self.backup_path = self.root / 'annotations.backup.json'
        self.lock = threading.RLock()
        source_bytes = self.dataset_path.read_bytes()
        self.dataset_sha256 = hashlib.sha256(source_bytes).hexdigest()
        self.dataset = _read_json(source_bytes)
        self._validate_dataset()
        self.frames = {frame['id']: copy.deepcopy(frame) for frame in self.dataset['frames']}
        self.annotations = {}
        if self.annotation_path.exists():
            self.annotations = self._load_annotations()

    def _validate_dataset(self):
        dataset = self.dataset
        if (not isinstance(dataset, dict) or type(dataset.get('schema_version')) is not int
                or dataset.get('schema_version') != 1
                or dataset.get('classes') != CLASSES or not isinstance(dataset.get('frames'), list)
                or not isinstance(dataset.get('videos'), list)):
            raise ValueError('Invalid dataset catalog or class definitions.')
        ids, filenames = set(), set()
        for frame in dataset['frames']:
            if not isinstance(frame, dict):
                raise ValueError('Invalid frame metadata.')
            frame_id, filename = frame.get('id'), frame.get('filename')
            if (not isinstance(frame_id, str) or not SAFE_ID.fullmatch(frame_id)
                    or frame_id in ids or not isinstance(filename, str)
                    or Path(filename).name != filename or '/' in filename or '\\' in filename
                    or ':' in filename or filename in filenames
                    or Path(filename).suffix.lower() not in ('.jpg', '.jpeg', '.png')
                    or not _integer(frame.get('width'), 1) or not _integer(frame.get('height'), 1)
                    or not _integer(frame.get('frame_index'))
                    or not _number(frame.get('timestamp_seconds')) or frame['timestamp_seconds'] < 0
                    or not isinstance(frame.get('video'), str) or not frame['video']):
                raise ValueError('Invalid or duplicate frame metadata.')
            candidate = (self.images_root / filename).resolve()
            if candidate.parent != self.images_root or not candidate.is_file():
                raise ValueError('A catalog image is missing or outside the images folder.')
            ids.add(frame_id)
            filenames.add(filename)

    def _validate_edit(self, frame, edit):
        if not isinstance(edit, dict):
            raise ValueError('Send an annotation object.')
        revision = edit.get('revision')
        if not _integer(revision):
            raise ValueError('The frame revision must be a nonnegative integer.')
        status = edit.get('status')
        if not isinstance(status, str) or status not in STATUSES:
            raise ValueError('Choose a valid frame review status.')
        boxes = edit.get('boxes')
        if not isinstance(boxes, list) or len(boxes) > MAX_BOXES:
            raise ValueError('Send a valid list of leaf boxes.')
        normalized, ids = [], set()
        for box in boxes:
            if not isinstance(box, dict):
                raise ValueError('Each leaf box must be an object.')
            box_id = box.get('id')
            if (not isinstance(box_id, str) or not box_id.strip() or len(box_id) > 128
                    or box_id in ids or any(ord(char) < 32 for char in box_id)):
                raise ValueError('Leaf boxes need unique, nonblank IDs.')
            class_id = box.get('class_id')
            if type(class_id) is not int or class_id not in (0, 1):
                raise ValueError('Leaf classes must be healthy (0) or unhealthy (1).')
            values = [box.get(key) for key in ('x', 'y', 'width', 'height')]
            if not all(_number(value) for value in values):
                raise ValueError('Leaf box coordinates must be finite numbers.')
            x, y, width, height = values
            if (x < 0 or y < 0 or width <= 0 or height <= 0
                    or x + width > frame['width'] or y + height > frame['height']):
                raise ValueError('Leaf boxes must stay inside the image and have positive size.')
            normalized.append({'id': box_id, 'class_id': class_id, 'x': x, 'y': y,
                               'width': width, 'height': height})
            ids.add(box_id)
        if status == 'reviewed' and not normalized and edit.get('confirmed_empty') is not True:
            raise ValueError('Confirm that this reviewed image intentionally contains no leaf boxes.')
        return {'boxes': normalized, 'status': status, 'revision': revision,
                'confirmed_empty': status == 'reviewed' and not normalized}

    def _load_annotations(self):
        saved = _read_json(self.annotation_path.read_bytes())
        if (not isinstance(saved, dict) or saved.get('schema_version') != 1
                or saved.get('dataset_sha256') != self.dataset_sha256
                or not isinstance(saved.get('frames'), dict)):
            raise ValueError('Saved annotations do not match this dataset; preserve them before continuing.')
        result = {}
        for frame_id, edit in saved['frames'].items():
            if frame_id not in self.frames:
                raise ValueError('Saved annotations refer to an unknown frame.')
            validated = self._validate_edit(self.frames[frame_id], edit)
            if validated['revision'] < 1:
                raise ValueError('Invalid saved frame revision.')
            result[frame_id] = validated
        return result

    def _frame(self, frame_id):
        frame = copy.deepcopy(self.frames[frame_id])
        edit = self.annotations.get(frame_id, {'boxes': [], 'status': 'unreviewed', 'revision': 0})
        frame.update(copy.deepcopy(edit))
        return frame

    def snapshot(self):
        with self.lock:
            frames = [self._frame(frame_id) for frame_id in self.frames]
            counts = {'total': len(frames), 'reviewed': 0, 'draft': 0, 'skipped': 0}
            for frame in frames:
                if frame['status'] in counts:
                    counts[frame['status']] += 1
            metadata = {key: copy.deepcopy(value) for key, value in self.dataset.items() if key != 'frames'}
            return {'dataset': metadata, 'frames': frames, 'counts': counts}

    def save(self, frame_id, body):
        with self.lock:
            if frame_id not in self.frames:
                raise KeyError(frame_id)
            edit = self._validate_edit(self.frames[frame_id], body)
            current = self.annotations.get(frame_id, {}).get('revision', 0)
            if edit['revision'] != current:
                raise RevisionConflict('This frame changed since you loaded it. Reload the saved frame before saving again.')
            edit['revision'] = current + 1
            next_annotations = dict(self.annotations)
            next_annotations[frame_id] = edit
            document = {'schema_version': 1, 'dataset_sha256': self.dataset_sha256,
                        'updated_at': _now(), 'frames': next_annotations}
            encoded = _json_bytes(document)
            if self.annotation_path.exists():
                _atomic_write(self.backup_path, self.annotation_path.read_bytes())
            _atomic_write(self.annotation_path, encoded)
            self.annotations = next_annotations
            return self._frame(frame_id)

    def image_path(self, frame_id):
        if frame_id not in self.frames:
            raise KeyError(frame_id)
        path = (self.images_root / self.frames[frame_id]['filename']).resolve()
        if path.parent != self.images_root or not path.is_file():
            raise FileNotFoundError('Image unavailable.')
        return path

    def export(self):
        """Return a seekable ZIP spool. The caller owns and must close it."""
        with self.lock:
            reviewed = [self._frame(frame_id) for frame_id in self.frames
                        if self.annotations.get(frame_id, {}).get('status') == 'reviewed']
        if not reviewed:
            raise NothingReviewed('Review at least one image before exporting.')
        spool = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode='w+b')
        try:
            provenance = []
            with zipfile.ZipFile(spool, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                for frame in reviewed:
                    original = self.image_path(frame['id'])
                    image_name = f"images/{frame['id']}{original.suffix.lower()}"
                    label_name = f"labels/{frame['id']}.txt"
                    archive.write(original, image_name, compress_type=zipfile.ZIP_STORED)
                    lines = []
                    for box in frame['boxes']:
                        cx = (box['x'] + box['width'] / 2) / frame['width']
                        cy = (box['y'] + box['height'] / 2) / frame['height']
                        width, height = box['width'] / frame['width'], box['height'] / frame['height']
                        lines.append(f"{box['class_id']} {cx:.10f} {cy:.10f} {width:.10f} {height:.10f}")
                    archive.writestr(label_name, '\n'.join(lines) + ('\n' if lines else ''))
                    provenance.append({**frame, 'image': image_name, 'label': label_name,
                                       'annotation_source': 'manual'})
                archive.writestr('classes.txt', 'healthy\nunhealthy\n')
                archive.writestr('names.json', _json_bytes({'0': 'healthy', '1': 'unhealthy'}))
                archive.writestr('dataset.yaml',
                                 '# Reviewed manual labels; no training/validation split assigned.\n'
                                 'path: .\nnames:\n  0: healthy\n  1: unhealthy\n'
                                 '# Split by physical plant/capture session across videos; video-only splits can leak leaves.\n'
                                 '# Prefer new held-out plants or capture sessions before setting train/val.\n')
                archive.writestr('manifest.json', _json_bytes({
                    'schema_version': 1, 'exported_at': _now(), 'annotation_source': 'manual',
                    'source_dataset_sha256': self.dataset_sha256, 'classes': CLASSES,
                    'dataset': {key: value for key, value in self.dataset.items() if key != 'frames'},
                    'frames': provenance}))
                archive.writestr('README.txt',
                                 'PlantAI manual leaf annotations\n\n'
                                 'Only frames explicitly marked reviewed are included. Draft, skipped and '
                                 'unreviewed frames are excluded. An empty label file means the reviewer '
                                 'confirmed that the image intentionally has zero boxes.\n\n'
                                 'YOLO rows: class_id center_x center_y width height, normalized to [0,1]. '
                                 'Class 0 is healthy; class 1 is unhealthy. These labels describe the '
                                 'reviewer\'s visible healthy/unhealthy examples, not a validated diagnosis.\n\n'
                                 'Images preserve the sampled source pixels. manifest.json records source '
                                 'video, frame index, timestamp, dimensions, saved boxes and revision. '
                                 'No videos or model-generated boxes are included.\n\n'
                                 'No train/validation/test split was created. The same physical plants '
                                 'and neighboring leaves may recur across different source videos, so '
                                 'splitting by video alone does not prevent evaluation leakage. Group '
                                 'all appearances of each physical plant and capture session across '
                                 'videos. Prefer newly captured held-out plants or capture sessions for '
                                 'evaluation, and keep related frames out of training. Update '
                                 'dataset.yaml with those paths. This export has not trained any model.\n')
            spool.seek(0)
            return spool
        except Exception:
            spool.close()
            raise


class AnnotationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, store, web_root=None):
        if address[0] != '127.0.0.1':
            raise ValueError('The annotation server must bind to 127.0.0.1.')
        self.store = store
        self.web_root = Path(web_root or ROOT / 'dataset/annotate').resolve()
        super().__init__(address, AnnotationHandler)


class AnnotationHandler(BaseHTTPRequestHandler):
    server_version = 'PlantAI-Annotation'

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, fmt, *args):
        if len(args) > 1 and str(args[1]).startswith('5'):
            LOG.warning(fmt, *args)

    def _local_host(self):
        hosts = self.headers.get_all('Host', [])
        return len(hosts) == 1 and hosts[0] in (
            f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

    def _headers(self, code, mime, length, extras=None):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; "
                         "style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        for name, value in (extras or {}).items():
            self.send_header(name, value)
        self.end_headers()

    def _json(self, body, status=200):
        data = _json_bytes(body)
        self._headers(status, 'application/json; charset=utf-8', len(data))
        self.wfile.write(data)

    def do_GET(self):
        try:
            if not self._local_host():
                return self._json({'error': 'Local access only.'}, 403)
            path = urlsplit(self.path).path
            if path == '/api/health':
                return self._json({'application': 'plantai-dataset-annotation', 'version': 1})
            if path == '/api/state':
                return self._json(self.server.store.snapshot())
            if path == '/api/export':
                with self.server.store.export() as archive:
                    archive.seek(0, os.SEEK_END)
                    length = archive.tell()
                    archive.seek(0)
                    self._headers(200, 'application/zip', length, {
                        'Content-Disposition': 'attachment; filename="plantai-reviewed-annotations.zip"'})
                    shutil.copyfileobj(archive, self.wfile, length=65536)
                return
            if path.startswith('/images/'):
                image = self.server.store.image_path(unquote(path[len('/images/'):]))
                data = image.read_bytes()
                self._headers(200, mimetypes.guess_type(image.name)[0] or 'image/jpeg', len(data))
                self.wfile.write(data)
                return
            files = {'/': 'index.html', '/index.html': 'index.html', '/app.js': 'app.js', '/app.css': 'app.css'}
            if path not in files:
                return self._json({'error': 'Not found.'}, 404)
            asset = (self.server.web_root / files[path]).resolve()
            if asset.parent != self.server.web_root:
                return self._json({'error': 'Not found.'}, 404)
            data = asset.read_bytes()
            self._headers(200, mimetypes.guess_type(asset.name)[0] or 'text/plain', len(data))
            self.wfile.write(data)
        except NothingReviewed as error:
            self._json({'error': str(error)}, 409)
        except (KeyError, FileNotFoundError):
            self._json({'error': 'Not found.'}, 404)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass
        except Exception:
            LOG.exception('Annotation read failed')
            self._json({'error': 'Unable to load annotation data.'}, 500)

    def do_POST(self):
        try:
            origin = self.headers.get('Origin')
            content_type = self.headers.get('Content-Type', '').split(';')[0].strip().lower()
            if (not self._local_host() or self.headers.get('X-PlantAI') != 'dataset-annotation'
                    or (origin and origin != 'http://' + self.headers.get('Host', ''))
                    or self.headers.get('Sec-Fetch-Site') == 'cross-site'
                    or content_type != 'application/json'):
                return self._json({'error': 'Request not allowed.'}, 403)
            path = urlsplit(self.path).path
            if not path.startswith('/api/frames/'):
                return self._json({'error': 'Not found.'}, 404)
            lengths = self.headers.get_all('Content-Length', [])
            if self.headers.get('Transfer-Encoding') or len(lengths) != 1:
                return self._json({'error': 'A bounded JSON request is required.'}, 400)
            try:
                length = int(lengths[0])
            except ValueError:
                return self._json({'error': 'Invalid request length.'}, 400)
            if length > MAX_BODY_BYTES:
                return self._json({'error': 'Annotation request is too large.'}, 413)
            if length <= 0:
                return self._json({'error': 'Send a JSON annotation object.'}, 400)
            body = _read_json(self.rfile.read(length))
            result = self.server.store.save(unquote(path[len('/api/frames/'):]), body)
            self._json(result)
        except RevisionConflict as error:
            self._json({'error': str(error)}, 409)
        except (ValueError, TypeError, UnicodeError) as error:
            self._json({'error': str(error) or 'Invalid annotation request.'}, 400)
        except KeyError:
            self._json({'error': 'Frame not found.'}, 404)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass
        except Exception:
            LOG.exception('Annotation save failed')
            self._json({'error': 'Could not save annotations. Your previous saved work is unchanged.'}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--port', type=int, default=8769)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Invalid local port.')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        store = AnnotationStore(args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    server = AnnotationServer(('127.0.0.1', args.port), store)
    LOG.info('Manual annotation ready at http://127.0.0.1:%s (%s frames)', args.port, len(store.frames))
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
