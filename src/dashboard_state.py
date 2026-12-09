"""Local inspection sessions, QR boundaries, and conservative leaf track estimates.

All detections entering this module must be positive classifier matches. A missing
match never means healthy. Tracking is an estimate: rapid motion or long occlusion
can create a new track for a previously seen leaf. Only completed scans are saved
as results; in-progress tracks are deliberately discarded after a lost stream.

``current.json`` is the authoritative, atomically replaced metadata catalog.
Per-session ``session.json`` files are best-effort readable mirrors. Crops are
written before the catalog commit; failed commits leave no published result.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import logging
import os
from pathlib import Path
import re
import threading
import time
import uuid

import cv2
import numpy as np


WAITING_COLOR = '#dce4e8'
_IDENTIFIER = re.compile(r'^[0-9a-f]{32}$')


def health_color(unhealthy_percent: float) -> str:
    """Continuous green-yellow-red ramp, saturated at 60% unhealthy."""
    fraction = max(0., min(1., float(unhealthy_percent) / 60.))
    anchors = ((35, 164, 109), (237, 191, 64), (220, 66, 69))
    first, second = (anchors[0], anchors[1]) if fraction <= .5 else (anchors[1], anchors[2])
    local = fraction * 2 if fraction <= .5 else (fraction - .5) * 2
    return '#' + ''.join(f'{round(a + (b - a) * local):02x}' for a, b in zip(first, second))


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _iou(first, second):
    intersection = (max(0., min(first[2], second[2]) - max(first[0], second[0]))
                    * max(0., min(first[3], second[3]) - max(first[1], second[1])))
    area_a = (first[2] - first[0]) * (first[3] - first[1])
    area_b = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(1e-8, area_a + area_b - intersection)


def _appearance(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    histogram /= max(1., float(histogram.sum()))
    thumbnail = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    return histogram, thumbnail


def _appearance_distance(first, second):
    histogram = float(np.abs(first[0] - second[0]).sum()) / 2
    pixels = float(np.abs(first[1] - second[1]).mean())
    return .65 * histogram + .35 * pixels


def _empty_plant(slot):
    return {'slot': slot, 'id': None, 'status': 'waiting', 'healthy_count': 0,
            'unhealthy_count': 0, 'unhealthy_percent': None,
            'color': WAITING_COLOR, 'crops': []}


class ScanManager:
    """Thread-safe session owner; input times use the injected monotonic clock.

    ``frame_number`` must be monotonically increasing within the live reader.
    The QR and inference streams have independent last-frame guards. Returning
    ``False`` from submit_analysis means the result was stale or for another scan.
    """

    def __init__(self, storage_root=None, *, clock=time.monotonic, completion_mode='qr'):
        if completion_mode not in ('qr', 'manual'):
            raise ValueError('Unknown plant completion mode.')
        self.completion_mode = completion_mode
        self.storage_root = Path(storage_root or Path(__file__).resolve().parents[1] / 'data' / 'Dashboard')
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.RLock()
        self._connected = False
        self._generation = 0
        self._sessions = {}
        self._current = None
        self._clear_scan()
        self._load()

    def _clear_scan(self):
        self._tracks = []
        self._scan_id = None
        self._active_slot = None
        self._started_at = None
        self._start_frame = -1
        self._last_analysis_frame = -1
        self._last_analysis_at = None
        self._analysis_started = False
        self._last_qr_frame = -1
        self._qr_candidate = None
        self._qr_hits = 0
        self._qr_seen_at = None
        self._absent_since = None
        self._last_absent_at = None
        self._absent_frames = 0
        self._end_armed = False
        self._start_blocked_id = None
        self._blocked_absent_since = None
        self._blocked_absent_frames = 0

    @contextmanager
    def _transition(self):
        """Roll back a failed metadata commit without copying track images.

        Call only while holding the lock, at scan/session boundaries. These
        transitions replace track lists rather than mutate their contents.
        """
        previous = dict(self.__dict__)
        previous['_sessions'] = dict(self._sessions)
        if self._current in self._sessions:
            previous['_sessions'][self._current] = copy.deepcopy(self._session())
        try:
            yield
        except BaseException:
            self.__dict__.update(previous)
            raise

    def _load(self):
        catalog = None
        catalog_path = self.storage_root / 'current.json'
        try:
            if catalog_path.exists():
                catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
                if not isinstance(catalog, dict) or not isinstance(catalog.get('id'), str):
                    raise ValueError('Invalid session catalog.')
                if 'sessions' in catalog and not isinstance(catalog['sessions'], dict):
                    raise ValueError('Invalid session catalog.')
        except (OSError, ValueError, TypeError) as exc:
            raise OSError('Saved session catalog could not be read; existing data was left unchanged.') from exc
        authoritative = isinstance(catalog, dict) and isinstance(catalog.get('sessions'), dict)
        if authoritative:
            candidates = [(identifier, value) for identifier, value in catalog['sessions'].items()]
        else:
            candidates = []
            for path in self.storage_root.glob('*/session.json'):
                if not _IDENTIFIER.fullmatch(path.parent.name):
                    continue
                try:
                    candidates.append((path.parent.name, json.loads(path.read_text(encoding='utf-8'))))
                except (OSError, ValueError, TypeError):
                    continue
        modified_any = False
        for identifier, value in candidates:
            try:
                if (not _IDENTIFIER.fullmatch(identifier) or value.get('id') != identifier or not isinstance(value.get('plants'), list)
                        or not 1 <= len(value['plants']) <= 6):
                    if authoritative:
                        raise ValueError('Invalid stored session.')
                    continue
                # No unfinished result is resumable after a process restart.
                modified = False
                for plant in value['plants']:
                    if plant.get('status') == 'scanning':
                        identifier = plant.get('id')
                        plant.update(_empty_plant(plant['slot']), id=identifier, status='retry')
                        modified = True
                value['active_plant_id'] = None
                if modified or value.get('status') == 'scanning':
                    value['status'] = 'interrupted'
                    value['message'] = 'Reconnect the glasses and scan the top QR to restart this plant.'
                    modified_any = True
                self._sessions[value['id']] = value
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                if authoritative:
                    raise OSError('Saved session catalog is invalid; existing data was left unchanged.') from exc
                continue
        if authoritative and catalog['id'] not in self._sessions:
            raise OSError('Saved session catalog has no current session; existing data was left unchanged.')
        try:
            current = catalog['id']
            self._current = current if current in self._sessions else None
        except (OSError, ValueError, TypeError, KeyError):
            pass
        if self._current is None and self._sessions:
            self._current = max(self._sessions, key=lambda key: self._sessions[key]['created_at'])
        if modified_any:
            self._save()

    def _session(self):
        return self._sessions.get(self._current)

    def _save(self):
        session = self._session()
        if session is not None:
            # One atomic catalog is the commit point for all session metadata,
            # including creating a session while archiving an unfinished one.
            _atomic_json(self.storage_root / 'current.json',
                         {'schema_version': 1, 'id': session['id'], 'sessions': self._sessions})
            # Per-session files are convenient exports, not the source of truth.
            # Failure here must not report a failed commit after it succeeded.
            for stored in self._sessions.values():
                try:
                    _atomic_json(self.storage_root / stored['id'] / 'session.json', stored)
                except Exception:
                    logging.getLogger(__name__).exception('Could not update session metadata mirror')

    def create_session(self, plant_count):
        if isinstance(plant_count, bool) or not isinstance(plant_count, int) or not 1 <= plant_count <= 6:
            raise ValueError('Enter a valid number of plants.')
        with self._lock, self._transition():
            if self._active_slot is not None:
                self._interrupt(persist=False)
            self._generation += 1
            self._clear_scan()
            identifier = uuid.uuid4().hex
            self._current = identifier
            self._sessions[identifier] = {
                'id': identifier, 'created_at': _utc(), 'expected_count': plant_count,
                'completed_count': 0, 'status': 'awaiting_qr',
                'message': 'Scan the top QR to begin.' if self._connected else 'Connect the glasses to begin.',
                'active_plant_id': None, 'plants': [_empty_plant(slot) for slot in range(1, plant_count + 1)]}
            self._save()
            return copy.deepcopy(self._session())

    def _interrupt(self, *, persist=True):
        session = self._session()
        if session is None:
            return
        if self._active_slot is not None:
            plant = session['plants'][self._active_slot - 1]
            identifier = plant['id']
            plant.update(_empty_plant(plant['slot']), id=identifier, status='retry')
        session.update(status='interrupted', active_plant_id=None,
                       message='Connection lost. Scan the top QR again when the stream returns.')
        self._generation += 1
        self._clear_scan()
        if persist:
            self._save()

    def set_connection(self, connected: bool):
        with self._lock:
            connected = bool(connected)
            if self._connected == connected:
                return
            with self._transition():
                self._set_connection_commit(connected)

    def _set_connection_commit(self, connected):
        self._connected = connected
        session = self._session()
        if not connected:
            if session and session['status'] != 'complete':
                self._interrupt()
            else:
                self._generation += 1
                self._clear_scan()
        elif session and session['status'] != 'complete':
            self._generation += 1
            self._clear_scan()
            session.update(status='awaiting_qr', active_plant_id=None,
                           message='Scan the top QR to begin.')
            self._save()

    def context(self):
        with self._lock:
            session = self._session()
            return self._generation, session['active_plant_id'] if session else None

    def observe_qr(self, texts, frame_number, received_at, now=None):
        now = self._clock() if now is None else now
        with self._lock:
            session = self._session()
            if (not self._connected or not session or session['status'] == 'complete'
                    or frame_number <= self._last_qr_frame
                    or not math.isfinite(received_at) or not 0 <= now - received_at <= 1.2):
                return
            self._last_qr_frame = frame_number
            texts = list(dict.fromkeys(text for text in texts if isinstance(text, str) and text.strip()))
            identifier = session['active_plant_id']
            if identifier is not None:
                if self.completion_mode == 'manual':
                    # The QR identifies the plant once. Subsequent sightings
                    # cannot finish it or switch to a different plant.
                    return
                if identifier not in texts:
                    if self._absent_since is None:
                        self._absent_since = received_at
                    self._absent_frames += 1
                    self._last_absent_at = received_at
                    if (self._analysis_started and self._absent_frames >= 3
                            and received_at - self._absent_since >= 1.2):
                        self._end_armed = True
                    self._qr_candidate, self._qr_hits = None, 0
                    return
                # The inference worker may have finished after the last absent
                # QR observation. Its accepted analysis still satisfies arming.
                if (not self._end_armed and self._analysis_started and self._absent_frames >= 3
                        and self._last_absent_at - self._absent_since >= 1.2):
                    self._end_armed = True
                if not self._end_armed:
                    self._absent_since, self._last_absent_at, self._absent_frames = None, None, 0
                    self._qr_candidate, self._qr_hits = None, 0
                    return
                candidate = identifier
            else:
                if self._start_blocked_id is not None:
                    if self._start_blocked_id in texts:
                        self._blocked_absent_since, self._blocked_absent_frames = None, 0
                    else:
                        if self._blocked_absent_since is None:
                            self._blocked_absent_since = received_at
                        self._blocked_absent_frames += 1
                        if (self._blocked_absent_frames >= 3
                                and received_at - self._blocked_absent_since >= 1.2):
                            self._start_blocked_id = None
                # Simultaneously visible QR codes cannot unambiguously begin a plant.
                if len(texts) != 1:
                    self._qr_candidate, self._qr_hits = None, 0
                    return
                candidate = texts[0]
                if candidate == self._start_blocked_id:
                    self._qr_candidate, self._qr_hits = None, 0
                    return
                if any(plant['id'] == candidate and plant['status'] == 'complete' for plant in session['plants']):
                    self._qr_candidate, self._qr_hits = None, 0
                    return
                pending = next((plant for plant in session['plants'] if plant['status'] != 'complete'), None)
                if pending is None or (pending['status'] == 'retry' and pending['id'] != candidate):
                    self._qr_candidate, self._qr_hits = None, 0
                    return
            if self._qr_candidate == candidate and self._qr_seen_at is not None and received_at - self._qr_seen_at <= 2.:
                self._qr_hits += 1
            else:
                self._qr_candidate, self._qr_hits = candidate, 1
            self._qr_seen_at = received_at
            if self._qr_hits < 2:
                return
            if identifier is None:
                self._start(candidate, received_at, frame_number)
            else:
                self._finish()

    def _start(self, identifier, received_at, frame_number):
        with self._transition():
            self._start_commit(identifier, received_at, frame_number)

    def _start_commit(self, identifier, received_at, frame_number):
        session = self._session()
        plant = next(plant for plant in session['plants'] if plant['status'] != 'complete')
        self._generation += 1
        self._clear_scan()
        self._scan_id = uuid.uuid4().hex
        self._active_slot = plant['slot']
        self._started_at = received_at
        self._start_frame = frame_number
        self._last_qr_frame = frame_number
        plant.update(_empty_plant(plant['slot']), id=identifier, status='scanning')
        session.update(status='scanning', active_plant_id=identifier,
                       message=('Move down the plant, then click Finish plant.' if self.completion_mode == 'manual'
                                else 'Move down the plant, then scan its bottom QR.'))
        self._save()

    @staticmethod
    def _candidates(frame, detections):
        height, width = frame.shape[:2]
        valid = []
        for detection in detections:
            status = detection.get('status')
            box, score = detection.get('box'), detection.get('score')
            if (status not in ('healthy', 'unhealthy') or not isinstance(box, (tuple, list, np.ndarray))
                    or len(box) != 4 or not all(isinstance(v, (int, float, np.number)) and math.isfinite(v) for v in box)
                    or not isinstance(score, (int, float, np.number)) or not math.isfinite(score) or not 0 < score <= 1):
                continue
            left, top, right, bottom = (max(0, min(width, int(box[0]))), max(0, min(height, int(box[1]))),
                                       max(0, min(width, int(math.ceil(box[2])))), max(0, min(height, int(math.ceil(box[3])))))
            if right - left < 8 or bottom - top < 8:
                continue
            crop = frame[top:bottom, left:right].copy()
            appearance = _appearance(crop)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            quality = math.sqrt(crop.shape[0] * crop.shape[1]) * (.3 + min(1., sharpness / 200)) * float(score)
            if max(crop.shape[:2]) > 512:
                factor = 512 / max(crop.shape[:2])
                crop = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            valid.append({'box': [left / width, top / height, right / width, bottom / height],
                          'status': status, 'score': float(score), 'crop': crop,
                          'appearance': appearance, 'quality': quality})
        # Near-identical conflicting labels are ambiguous, not a score contest.
        conflicting = set()
        for index, item in enumerate(valid):
            for other_index in range(index):
                other = valid[other_index]
                if _iou(item['box'], other['box']) >= .85 and item['status'] != other['status']:
                    conflicting.update((index, other_index))
        result = []
        for index in sorted(range(len(valid)), key=lambda index: -valid[index]['score']):
            item = valid[index]
            if index in conflicting or any(_iou(item['box'], other['box']) >= .9 for other in result):
                continue
            result.append(item)
        return result

    def submit_analysis(self, generation, plant_id, frame, detections, received_at, frame_number):
        with self._lock:
            session = self._session()
            if (not self._connected or not session or self._active_slot is None
                    or generation != self._generation or plant_id != session['active_plant_id']
                    or frame_number <= max(self._start_frame, self._last_analysis_frame)
                    or not math.isfinite(received_at) or received_at < self._started_at
                    or not 0 <= self._clock() - received_at <= 4.
                    or (self._last_analysis_at is not None and received_at <= self._last_analysis_at)):
                return False
            if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                return False
            self._last_analysis_frame = frame_number
            self._last_analysis_at = received_at
            self._analysis_started = True
            candidates = self._candidates(frame, detections)
            self._update_tracks(candidates, received_at)
            self._update_counts(session['plants'][self._active_slot - 1])
            return True

    def _update_tracks(self, candidates, received_at):
        possibilities = {}
        for candidate_index, candidate in enumerate(candidates):
            matches = []
            for track_index, track in enumerate(self._tracks):
                if received_at - track['last_seen'] > 3.:
                    continue
                overlap = _iou(candidate['box'], track['box'])
                distance = _appearance_distance(candidate['appearance'], track['appearance'])
                if overlap >= .3 and distance <= .38:
                    matches.append((track_index, .8 * overlap + .2 * (1 - distance)))
            matches.sort(key=lambda match: -match[1])
            possibilities[candidate_index] = matches
        chosen = {}
        ambiguous_candidates = set()
        for candidate_index, matches in possibilities.items():
            if not matches:
                continue
            if len(matches) > 1 and matches[0][1] - matches[1][1] < .12:
                ambiguous_candidates.add(candidate_index)
                continue
            track_index, value = matches[0]
            chosen.setdefault(track_index, []).append((candidate_index, value))
        assignments = {}
        for track_index, values in chosen.items():
            values.sort(key=lambda item: -item[1])
            if len(values) > 1:
                # Never silently merge two visible leaves into one existing track.
                ambiguous_candidates.update(index for index, _ in values)
            else:
                assignments[values[0][0]] = track_index
        for index, candidate in enumerate(candidates):
            if index in ambiguous_candidates:
                continue
            if index in assignments:
                track = self._tracks[assignments[index]]
            else:
                track = {'id': f'leaf-{len(self._tracks) + 1:04d}', 'votes': {'healthy': 0., 'unhealthy': 0.},
                         'hits': {'healthy': 0, 'unhealthy': 0}, 'best': {}}
                self._tracks.append(track)
            status = candidate['status']
            track['votes'][status] += candidate['score']
            track['hits'][status] += 1
            track.update(box=candidate['box'], appearance=candidate['appearance'], last_seen=received_at)
            if status not in track['best'] or candidate['quality'] > track['best'][status]['quality']:
                track['best'][status] = {'quality': candidate['quality'], 'crop': candidate['crop']}

    @staticmethod
    def _track_status(track):
        votes = track['votes']
        status = max(votes, key=votes.get)
        return status if track['hits'][status] >= 2 and votes[status] / max(1e-8, sum(votes.values())) >= .8 else None

    def _update_counts(self, plant):
        statuses = [self._track_status(track) for track in self._tracks]
        plant['healthy_count'] = statuses.count('healthy')
        plant['unhealthy_count'] = statuses.count('unhealthy')

    def _can_finish(self):
        session = self._session()
        return bool(self.completion_mode == 'manual' and self._connected and session
                    and session['status'] == 'scanning' and self._active_slot is not None
                    and self._scan_id is not None and any(self._track_status(track) for track in self._tracks))

    def finish_plant(self, session_id, scan_token):
        """Finish only the exact active manual scan, never a stale button action."""
        with self._lock:
            session = self._session()
            if self.completion_mode != 'manual':
                raise ValueError('This scan uses the bottom QR to finish.')
            if (not session or session_id != self._current or not scan_token
                    or scan_token != self._scan_id or self._active_slot is None
                    or session['status'] != 'scanning'):
                raise ValueError('This plant scan is no longer active. Refresh the dashboard.')
            if not self._connected:
                raise ValueError('Reconnect the glasses before finishing the plant.')
            if not self._can_finish():
                raise ValueError('Keep scanning until clear leaf matches are available.')
            self._finish()
            return copy.deepcopy(self._session())

    def _finish(self):
        with self._transition():
            self._finish_commit()

    def _finish_commit(self):
        session = self._session()
        plant = session['plants'][self._active_slot - 1]
        self._update_counts(plant)
        total = plant['healthy_count'] + plant['unhealthy_count']
        if total:
            crop_dir = self.storage_root / session['id'] / self._scan_id
            crop_dir.mkdir(parents=True, exist_ok=True)
            crops = []
            for track in self._tracks:
                status = self._track_status(track)
                if status is None:
                    continue
                filename = track['id'] + '.jpg'
                success, encoded = cv2.imencode('.jpg', track['best'][status]['crop'], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not success:
                    raise OSError('Could not save a leaf crop.')
                temporary = crop_dir / (filename + '.tmp')
                with temporary.open('wb') as stream:
                    stream.write(encoded.tobytes())
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, crop_dir / filename)
                crops.append({'id': track['id'], 'status': status,
                              'url': f'/crops/{session["id"]}/{self._scan_id}/{filename}'})
            percent = 100 * plant['unhealthy_count'] / total
            plant.update(status='complete', unhealthy_percent=round(percent, 1), color=health_color(percent),
                         crops=crops, completed_at=_utc())
        else:
            plant.update(status='retry', unhealthy_percent=None, color=WAITING_COLOR, crops=[])
        session['completed_count'] = sum(item['status'] == 'complete' for item in session['plants'])
        complete = session['completed_count'] == session['expected_count']
        session.update(active_plant_id=None, status='complete' if complete else 'awaiting_qr',
                       message=('All plants scanned.' if complete else 'Plant scanned. Scan the next plant’s top QR.'
                                if total else 'No clear leaf matches. Scan this plant’s top QR to try again.'))
        self._generation += 1
        last_qr_frame = self._last_qr_frame
        self._clear_scan()
        self._last_qr_frame = last_qr_frame
        self._start_blocked_id = plant['id']
        self._save()

    def reset_plant(self, slot):
        with self._lock, self._transition():
            session = self._session()
            if isinstance(slot, bool) or not isinstance(slot, int) or not session or not 1 <= slot <= len(session['plants']):
                raise KeyError('Plant not found.')
            if self._active_slot is not None and self._active_slot != slot:
                raise ValueError('Finish the current plant before resetting another plant.')
            self._generation += 1
            self._clear_scan()
            session['plants'][slot - 1] = _empty_plant(slot)
            session['completed_count'] = sum(item['status'] == 'complete' for item in session['plants'])
            session.update(active_plant_id=None, status='awaiting_qr' if self._connected else 'interrupted',
                           message='Scan the top QR to begin.' if self._connected else 'Connect the glasses to begin.')
            self._save()
            return copy.deepcopy(session)

    def snapshot(self):
        with self._lock:
            summaries = [{'id': session['id'], 'created_at': session['created_at'],
                          'expected_count': session['expected_count'], 'completed_count': session['completed_count'],
                          'status': session['status']}
                         for session in sorted(self._sessions.values(), key=lambda item: item['created_at'], reverse=True)]
            return {'session': copy.deepcopy(self._session()), 'sessions': summaries,
                    'workflow': {'completion_mode': self.completion_mode,
                                 'active_scan_token': self._scan_id,
                                 'can_finish': self._can_finish()}}

    def get_session(self, session_id):
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError('Session not found.')
            return copy.deepcopy(self._sessions[session_id])

    def get_plant(self, session_id, slot):
        with self._lock:
            session = self.get_session(session_id)
            if isinstance(slot, bool) or not isinstance(slot, int) or not 1 <= slot <= len(session['plants']):
                raise KeyError('Plant not found.')
            return dict(session['plants'][slot - 1], session_id=session_id)
