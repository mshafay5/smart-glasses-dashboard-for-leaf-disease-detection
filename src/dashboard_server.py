"""Loopback-only PlantAI dashboard, latest-frame previews and local scan storage."""
from __future__ import annotations

import argparse
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import mimetypes
from pathlib import Path
import sys
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/Xiaomi Live Receiver'))
sys.path.insert(0, str(ROOT))
from xiaomi_opencv import LatestFrameReader
from qr_registration import decode_qr
from dashboard_detector import DashboardDetector
from dashboard_state import ScanManager

LOG = logging.getLogger('plantai.dashboard')


def draw_leaf_box(frame, detection):
    """Draw label-free class cues in place on the exact analyzed BGR image.

    Healthy boxes are solid green; unhealthy boxes are dashed red. Clipping
    bounds the dashed-line work even when the detector predicts outside-frame
    coordinates. Unknown classes and malformed or degenerate boxes are ignored.
    """
    if not isinstance(detection, dict):
        return
    status, box = detection.get('status'), detection.get('box')
    if status not in ('healthy', 'unhealthy') or box is None:
        return
    try:
        if len(box) != 4:
            return
        coordinates = [float(value) for value in box]
    except (TypeError, ValueError):
        return
    if not all(math.isfinite(value) for value in coordinates):
        return
    height, width = frame.shape[:2]
    if not height or not width:
        return
    x1, y1, x2, y2 = [round(value) for value in coordinates]
    x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
    y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    if status == 'healthy':
        cv2.rectangle(frame, (x1, y1), (x2, y2), (82, 182, 43), 3, cv2.LINE_AA)
        return
    color, dash, gap = (71, 70, 231), 12, 8
    for x in range(x1, x2 + 1, dash + gap):
        end = min(x + dash - 1, x2)
        cv2.line(frame, (x, y1), (end, y1), color, 3, cv2.LINE_AA)
        cv2.line(frame, (x, y2), (end, y2), color, 3, cv2.LINE_AA)
    for y in range(y1, y2 + 1, dash + gap):
        end = min(y + dash - 1, y2)
        cv2.line(frame, (x1, y), (x1, end), color, 3, cv2.LINE_AA)
        cv2.line(frame, (x2, y), (x2, end), color, 3, cv2.LINE_AA)


def load_config(path):
    config = json.loads(Path(path).read_text('utf-8'))
    config.setdefault('completion_mode', 'manual')
    if config['completion_mode'] not in ('manual', 'qr'):
        raise ValueError('completion_mode must be manual or qr.')
    if not isinstance(config.get('stream_url'), str) or not config['stream_url'].startswith(('rtmp://', 'rtsp://')):
        raise ValueError('stream_url must be an RTMP or RTSP URL.')
    for name, low, high in [('port', 1024, 65535), ('preview_fps', 1, 30),
                            ('qr_interval_seconds', .05, 2), ('fresh_frame_seconds', .3, 3),
                            ('analysis_display_seconds', 1, 15), ('jpeg_quality', 30, 100)]:
        value = config.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'Invalid dashboard config: {name}')
    if type(config['port']) is not int or type(config['jpeg_quality']) is not int:
        raise ValueError('Port and JPEG quality must be integers.')
    model = config['model']
    engine = model.setdefault('engine', 'grounding_dino')
    if engine not in ('grounding_dino', 'yolo'):
        raise ValueError('Invalid detector engine.')
    if engine == 'yolo':
        if model.get('device') not in ('cuda', 'cpu') or model.get('precision') not in ('fp32', 'fp16'):
            raise ValueError('YOLO requires cuda/cpu and fp32/fp16 precision.')
        if model['device'] == 'cpu' and model['precision'] != 'fp32':
            raise ValueError('Use fp32 for CPU inference.')
        if type(model.get('imgsz')) is not int or not 32 <= model['imgsz'] <= 2048 or model['imgsz'] % 32:
            raise ValueError('YOLO image size must be a multiple of 32 between 32 and 2048.')
        for key in ('confidence', 'iou'):
            value = model.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'YOLO {key} must be between zero (exclusive) and one.')
        if type(model.get('max_det')) is not int or not 1 <= model['max_det'] <= 1000:
            raise ValueError('Invalid YOLO maximum detections.')
        if not isinstance(model.get('weights'), str) or not model['weights'].strip():
            raise ValueError('YOLO requires a local checkpoint path.')
        weights = Path(model['weights']).expanduser()
        if not weights.is_absolute():
            weights = ROOT / weights
        weights = weights.resolve()
        if weights.suffix.lower() != '.pt' or not weights.is_file() or not weights.stat().st_size:
            raise ValueError(f'YOLO checkpoint is missing or empty: {weights}')
        model['weights'] = str(weights)
        return config
    if model['device'] not in ('cuda', 'cpu') or model['precision'] not in ('fp32', 'fp16', 'bf16'):
        raise ValueError('Invalid model device or precision.')
    if not (type(model['shortest_edge']) is int and type(model['longest_edge']) is int
            and 32 <= model['shortest_edge'] <= model['longest_edge'] <= 2048):
        raise ValueError('Invalid model image edges.')
    cfg = config['classification']
    for name in ('leaf', 'healthy', 'unhealthy'):
        if not isinstance(cfg[name + '_prompt'], str) or not cfg[name + '_prompt'].strip():
            raise ValueError('Prompts must be nonblank strings.')
    for name in ('leaf_threshold', 'healthy_threshold', 'unhealthy_threshold', 'text_threshold'):
        if type(cfg[name]) not in (int, float) or not 0 <= cfg[name] <= 1:
            raise ValueError('Thresholds must be between zero and one.')
    for name in ('healthy_terms', 'unhealthy_terms'):
        if not isinstance(cfg[name], list) or not cfg[name] or not all(isinstance(s, str) and s.strip() for s in cfg[name]):
            raise ValueError('Positive class terms must be nonempty lists of words.')
    return config


class DashboardRuntime:
    """QR and video proceed independently of the single CUDA analysis worker."""
    def __init__(self, manager, config, reader=None, detector_factory=DashboardDetector):
        self.manager, self.config = manager, config
        self.reader = reader or LatestFrameReader(config['stream_url'])
        self.detector_factory = detector_factory
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.connected = False
        self.analyzer_state = 'loading'
        self.analysis_frame = None
        self.raw_frame = None
        self.threads = []

    def start(self):
        self.reader.start()
        for name, target in [('preview', self._preview_loop), ('qr', self._qr_loop), ('analysis', self._analysis_loop)]:
            thread = threading.Thread(target=target, name='dashboard-' + name, daemon=True)
            self.threads.append(thread)
            thread.start()
        return self

    def close(self):
        self.stop.set()
        self.reader.close()
        for thread in self.threads:
            thread.join(timeout=5)

    def _fresh(self, frame, received, status):
        return (frame is not None and status == 'LIVE'
                and 0 <= time.monotonic() - received <= self.config['fresh_frame_seconds'])

    def _encode(self, frame):
        ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.config['jpeg_quality']])
        if not ok:
            raise RuntimeError('Could not encode preview frame.')
        return data.tobytes()

    def _preview_loop(self):
        count, last_encode = -1, 0.
        previous_context = None
        while not self.stop.is_set():
            try:
                frame, received, status, number = self.reader.latest()
                connected = self._fresh(frame, received, status)
                with self.lock:
                    self.connected = connected
                    ready = self.analyzer_state == 'ready'
                    if not connected:
                        self.raw_frame = self.analysis_frame = None
                self.manager.set_connection(connected and ready)
                context = self.manager.context()
                if context != previous_context:
                    with self.lock:
                        self.analysis_frame = None
                    previous_context = context
                now = time.monotonic()
                if connected and number != count and now - last_encode >= 1 / self.config['preview_fps']:
                    encoded = self._encode(frame)
                    with self.lock:
                        self.raw_frame = (number, received, encoded)
                    count, last_encode = number, now
            except Exception:
                LOG.exception('Preview/storage worker failed')
                with self.lock:
                    self.connected = False
                    self.raw_frame = self.analysis_frame = None
                try:
                    self.manager.set_connection(False)
                except Exception:
                    LOG.exception('Could not persist the interrupted scan')
                self.stop.wait(.5)
            self.stop.wait(.02)

    def _qr_loop(self):
        last = -1
        while not self.stop.is_set():
            try:
                frame, received, status, number = self.reader.latest(after_count=last)
                if self._fresh(frame, received, status):
                    last = number
                    texts = [d['text'] for d in decode_qr(frame)]
                    self.manager.observe_qr(texts, number, received)
            except Exception:
                LOG.exception('QR observation failed')
            self.stop.wait(self.config['qr_interval_seconds'])

    def _analysis_loop(self):
        try:
            detector = self.detector_factory(self.config)
            with self.lock:
                self.analyzer_state = 'ready'
            LOG.info('Local detector ready: %s', self.config['model'].get('engine', 'grounding_dino'))
            last, report = -1, time.monotonic()
            while not self.stop.is_set():
                frame, received, status, number = self.reader.latest(after_count=last)
                if not self._fresh(frame, received, status):
                    self.stop.wait(.05)
                    continue
                last = number
                generation, plant_id = context = self.manager.context()
                if plant_id is None:
                    # Keep the loaded detector ready, but only run inference for
                    # a QR-registered scan. Raw preview and QR decoding continue.
                    with self.lock:
                        self.analysis_frame = None
                    self.stop.wait(.05)
                    continue
                result = detector.predict(frame)
                if self.stop.is_set():
                    break
                current, current_received, current_status, _ = self.reader.latest()
                with self.lock:
                    connected = self.connected
                if (not connected or not self._fresh(current, current_received, current_status)
                        or context != self.manager.context()
                        or time.monotonic() - received > self.config['analysis_display_seconds']):
                    continue
                if not self.manager.submit_analysis(generation, plant_id, frame, result['detections'], received, number):
                    continue
                annotated = frame.copy()
                for detection in result['detections']:
                    draw_leaf_box(annotated, detection)
                encoded = self._encode(annotated)
                with self.lock:
                    self.analysis_frame = (number, received, encoded, context)
                if time.monotonic() - report >= 30:
                    LOG.info('Analysis %.0f ms; classified leaves %s', result['pipeline_ms'], result['counts'])
                    report = time.monotonic()
        except Exception:
            LOG.exception('Detector stopped; restart the dashboard after resolving the error.')
            with self.lock:
                self.analyzer_state = 'error'
                self.analysis_frame = None
            self.manager.set_connection(False)

    def _display_frame_locked(self, kind, now, context=None):
        """Return the same usable frame for streaming and its status metadata."""
        item = self.raw_frame if kind == 'raw' else self.analysis_frame
        ttl = self.config['fresh_frame_seconds'] if kind == 'raw' else self.config['analysis_display_seconds']
        if not self.connected or not item or not 0 <= now - item[1] <= ttl:
            return None
        if kind == 'analyzed' and (context is None or context[1] is None or item[3] != context):
            return None
        return item

    def frame(self, kind):
        context = self.manager.context() if kind == 'analyzed' else None
        with self.lock:
            item = self._display_frame_locked(kind, time.monotonic(), context)
            return (item[0], item[2]) if item is not None else None

    def status(self):
        context = self.manager.context()
        with self.lock:
            now = time.monotonic()
            raw = self._display_frame_locked('raw', now)
            analyzed = self._display_frame_locked('analyzed', now, context)
            return {'stream': {'connected': raw is not None},
                    'analyzer': {'ready': self.analyzer_state == 'ready', 'state': self.analyzer_state,
                                 'has_frame': analyzed is not None,
                                 # Source receipt time includes processing delay;
                                 # encoding/completion and new raw frames do not reset it.
                                 'frame_age_seconds': now - analyzed[1] if analyzed is not None else None}}


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, runtime, manager, web_root, storage_root):
        self.runtime, self.manager = runtime, manager
        self.web_root, self.storage_root = Path(web_root).resolve(), Path(storage_root).resolve()
        super().__init__(address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = 'PlantAI'

    def log_message(self, format, *args):
        if args and str(args[1] if len(args) > 1 else '').startswith('5'):
            LOG.warning(format, *args)

    def _local_host(self):
        return self.headers.get('Host', '') in (
            f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

    def _headers(self, code, content_type, length=None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        if length is not None:
            self.send_header('Content-Length', str(length))
        self.end_headers()

    def _json(self, data, code=200):
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self._headers(code, 'application/json; charset=utf-8', len(payload))
        self.wfile.write(payload)

    def _file(self, root, relative):
        path = (root / unquote(relative)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return self._json({'error': 'Not found.'}, 404)
        payload = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        self._headers(200, mime, len(payload))
        self.wfile.write(payload)

    def do_GET(self):
        if not self._local_host():
            return self._json({'error': 'Local access only.'}, 403)
        url = urlsplit(self.path)
        try:
            if url.path == '/api/health':
                return self._json({'application': 'plantai-dashboard', 'version': 1})
            if url.path == '/api/state':
                state = self.server.manager.snapshot()
                state.update(self.server.runtime.status())
                return self._json(state)
            if url.path.startswith('/api/sessions/'):
                return self._json(self.server.manager.get_session(unquote(url.path.rsplit('/', 1)[1])))
            if url.path == '/api/plants':
                query = parse_qs(url.query)
                return self._json(self.server.manager.get_plant(query['session'][0], int(query['slot'][0])))
            if url.path in ('/stream/raw', '/stream/analyzed'):
                return self._stream(url.path.rsplit('/', 1)[1])
            if url.path.startswith('/crops/'):
                # Only generated JPEG crops are public, never session internals/config/logs.
                relative = unquote(url.path[len('/crops/'):])
                pieces = relative.split('/')
                if len(pieces) != 3 or any(not part or part in ('.', '..') for part in pieces) or not relative.endswith('.jpg'):
                    return self._json({'error': 'Not found.'}, 404)
                return self._file(self.server.storage_root, relative)
            if url.path.startswith('/api/'):
                return self._json({'error': 'Not found.'}, 404)
            return self._file(self.server.web_root, 'index.html' if url.path == '/' else url.path.lstrip('/'))
        except (KeyError, ValueError):
            self._json({'error': 'This result is not available.'}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            pass
        except Exception:
            LOG.exception('Dashboard read failed')
            self._json({'error': 'Unable to load results. Please try again.'}, 500)

    def do_POST(self):
        origin = self.headers.get('Origin')
        allowed = {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
        if (not self._local_host() or self.headers.get('X-PlantAI') != 'dashboard'
                or (origin and origin not in allowed)
                or self.headers.get('Content-Type', '').split(';')[0] != 'application/json'):
            return self._json({'error': 'Request not allowed.'}, 403)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError('Invalid request.')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('Invalid request.')
            if self.path == '/api/sessions':
                status = self.server.runtime.status()
                if not status['stream']['connected'] or not status['analyzer']['ready']:
                    return self._json({'error': 'Connect the glasses and wait for analysis to be ready.'}, 409)
                return self._json(self.server.manager.create_session(body.get('plant_count')), 201)
            if self.path == '/api/plants/finish':
                status = self.server.runtime.status()
                if not status['stream']['connected'] or not status['analyzer']['ready']:
                    return self._json({'error': 'Reconnect the glasses and restart this plant before finishing.'}, 409)
                try:
                    session = self.server.manager.finish_plant(body.get('session_id'), body.get('scan_token'))
                except (ValueError, KeyError, TypeError):
                    return self._json({'error': 'This scan is not ready to finish. Keep scanning and check the selected plant.'}, 409)
                return self._json(session)
            if self.path == '/api/plants/reset':
                current = self.server.manager.snapshot()['session']
                if current is None or current['id'] != body.get('session_id'):
                    return self._json({'error': 'Only the active session can be reset.'}, 409)
                self.server.manager.reset_plant(body.get('slot'))
                return self._json(self.server.manager.snapshot()['session'])
            return self._json({'error': 'Not found.'}, 404)
        except (ValueError, TypeError, KeyError) as error:
            # Core validation messages must be user-safe and must not expose the internal limit.
            LOG.info('Request rejected: %s', error)
            self._json({'error': 'Unable to start this scan. Check your entry and try again.'}, 400)
        except Exception:
            LOG.exception('Could not save dashboard change')
            self._json({'error': 'Unable to save this change. Your previous results are retained.'}, 500)

    def _stream(self, kind):
        self.connection.settimeout(5)
        self._headers(200, 'multipart/x-mixed-replace; boundary=plantai')
        last = None
        while not self.server.runtime.stop.is_set():
            item = self.server.runtime.frame(kind)
            if item is not None and item[0] != last:
                number, jpeg = item
                self.wfile.write(b'--plantai\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                 + str(len(jpeg)).encode('ascii') + b'\r\n\r\n' + jpeg + b'\r\n')
                self.wfile.flush()
                last = number
            self.server.runtime.stop.wait(.04)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'dashboard/config.json')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    (ROOT / 'logs').mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(ROOT / 'logs/dashboard.log', encoding='utf-8'), logging.StreamHandler()])
    config = load_config(args.config)
    from run import ensure_receiver
    ensure_receiver()
    storage = ROOT / 'data/Dashboard'
    manager = ScanManager(storage_root=storage, completion_mode=config['completion_mode'])
    runtime = DashboardRuntime(manager, config)
    server = DashboardHTTPServer(('127.0.0.1', config['port']), runtime, manager, ROOT / 'dashboard/web', storage)
    runtime.start()
    url = f"http://127.0.0.1:{config['port']}"
    LOG.info('Dashboard ready at %s', url)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()
        server.server_close()


if __name__ == '__main__':
    main()
