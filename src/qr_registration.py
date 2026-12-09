"""Decode QR text and durably register a small inspection session.

``decode_qr(frame)`` accepts an OpenCV BGR image and returns dictionaries with
exact ``text`` and polygon ``points``. QR contents are never executed or opened.
``QRRegistry(path, expected_count=5)`` resumes an existing JSON session or starts
an empty one. ``observe(detections, frame_number, received_at, now=None)`` returns
only newly saved records. Both times use the same monotonic clock (seconds).
Call these APIs from one worker thread; create another path for a new session.
"""

from collections import deque
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np


_DETECTOR = cv2.QRCodeDetector()


def decode_qr(frame):
    """Return decoded nonblank Unicode payloads and their image coordinates."""
    if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3) or frame.size == 0:
        return []
    results = []
    seen = set()

    def append(text, points):
        if not isinstance(text, str) or not text.strip() or text in seen or points is None:
            return
        polygon = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(polygon) < 3 or not np.isfinite(polygon).all():
            return
        results.append({"text": text, "points": polygon.tolist()})
        seen.add(text)

    try:
        _, texts, polygons, _ = _DETECTOR.detectAndDecodeMulti(frame)
        if polygons is not None:
            for payload, polygon in zip(texts, polygons):
                append(payload, polygon)
    except (cv2.error, UnicodeDecodeError):
        pass
    if not results:
        try:
            payload, polygon, _ = _DETECTOR.detectAndDecode(frame)
            append(payload, polygon)
        except (cv2.error, UnicodeDecodeError):
            pass
    if not results and min(frame.shape[:2]) >= 80:
        # OpenCV sometimes misses even pristine codes at particular scales.
        # Retry smaller, returning polygon coordinates in the original image.
        try:
            smaller = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            payload, polygon, _ = _DETECTOR.detectAndDecode(smaller)
            if polygon is not None:
                scale = np.array([frame.shape[1] / smaller.shape[1],
                                  frame.shape[0] / smaller.shape[0]])
                append(payload, polygon * scale)
        except (cv2.error, UnicodeDecodeError):
            pass
    return results


class QRRegistry:
    """Confirm on two fresh frames, deduplicate exact text, and save atomically.

    Public ``records`` entries have ``serial`` (one-based), ``text``, and an
    ISO-8601 UTC ``registered_at``. ``last_seen_text`` is the last fresh payload.
    Load validation raises ValueError; filesystem errors raise OSError. A failed
    save leaves in-memory records unchanged, so the GUI can report the failure
    and retry. Existing invalid files are never overwritten by construction.
    """

    def __init__(self, path, expected_count=5):
        if type(expected_count) is not int or expected_count < 1:
            raise ValueError("Expected QR count must be a positive integer.")
        self.path = Path(path)
        self.expected_count = expected_count
        self.records = []
        self.last_seen_text = ""
        self._pending = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._validate(data)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Cannot resume QR session {self.path}: {exc}") from exc
            self.records = data["records"]

    @property
    def remaining(self):
        return max(0, self.expected_count - len(self.records))

    def _validate(self, data):
        if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ValueError("Unsupported or missing QR session schema_version.")
        if type(data.get("expected_count")) is not int or data["expected_count"] != self.expected_count:
            raise ValueError("Saved expected_count does not match this session.")
        records = data.get("records")
        if not isinstance(records, list) or len(records) > self.expected_count:
            raise ValueError("Invalid QR session records or too many registrations.")
        seen = set()
        for serial, record in enumerate(records, 1):
            if not isinstance(record, dict) or type(record.get("serial")) is not int or record["serial"] != serial:
                raise ValueError("QR registration serial numbers must be consecutive.")
            payload = record.get("text")
            if not isinstance(payload, str) or not payload.strip() or payload in seen:
                raise ValueError("QR registrations must contain unique, nonblank text.")
            timestamp = record.get("registered_at")
            if not isinstance(timestamp, str):
                raise ValueError("QR registration is missing its UTC timestamp.")
            parsed = datetime.fromisoformat(timestamp)
            if parsed.utcoffset() != timedelta(0):
                raise ValueError("QR registration timestamps must use UTC.")
            seen.add(payload)

    def _save(self, records):
        data = {"schema_version": 1, "expected_count": self.expected_count, "records": records}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def observe(self, detections, frame_number, received_at, now=None):
        """Register text seen on >=2 distinct frames within the last two seconds.

        Frames more than one second old (or with a future timestamp) are ignored.
        Confirmation timing uses capture receipt, so decoding old video cannot
        create a registration. Preview display and registration are independent.
        """
        now = time.monotonic() if now is None else now
        if type(frame_number) is not int or not math.isfinite(now) or not math.isfinite(received_at):
            raise ValueError("Frame number must be an integer and times must be finite.")
        for payload in list(self._pending):
            recent = self._pending[payload]
            while recent and now - recent[0][1] > 2.0:
                recent.popleft()
            if not recent:
                del self._pending[payload]
        if received_at > now or now - received_at > 1.0:
            return []
        texts = list(dict.fromkeys(item.get("text") for item in detections
                                  if isinstance(item, dict) and isinstance(item.get("text"), str)
                                  and item["text"].strip()))
        registered = {record["text"] for record in self.records}
        additions = []
        for payload in texts:
            self.last_seen_text = payload
            if payload in registered or len(additions) >= self.remaining:
                continue
            recent = self._pending.setdefault(payload, deque())
            if all(number != frame_number for number, _ in recent):
                recent.append((frame_number, received_at))
            if len(recent) >= 2:
                additions.append({"serial": len(self.records) + len(additions) + 1,
                                  "text": payload,
                                  "registered_at": datetime.now(timezone.utc).isoformat()})
        if additions:
            updated = self.records + additions
            self._save(updated)
            self.records = updated
            for record in additions:
                self._pending.pop(record["text"], None)
        return additions
