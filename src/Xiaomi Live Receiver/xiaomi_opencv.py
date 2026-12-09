"""Read the glasses' existing RTMP stream. Does not start the glasses camera.

No recording or external API calls. LatestFrameReader can also supply frames
to a local scene-analysis application without queueing old frames.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import threading
import time

import cv2
import numpy as np

DEFAULT_URL = 'rtmp://127.0.0.1:1935/live/glasses'


class LatestFrameReader:
    def __init__(self, url=DEFAULT_URL):
        self.url = url
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.received_at = 0.0
        self.frames_received = 0
        self.connections = 0
        self.status = 'Connecting...'
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def latest(self, after_count=None):
        """Return a fresh BGR frame copy, its local arrival time, and status.

        Arrival time is not the camera exposure time or end-to-end latency.
        None is returned after three seconds without new frames.
        """
        with self.lock:
            fresh = self.frame is not None and time.monotonic() - self.received_at < 3
            changed = after_count is None or self.frames_received != after_count
            return (self.frame.copy() if fresh and changed else None,
                    self.received_at, self.status, self.frames_received)

    def _status(self, message, clear=False):
        with self.lock:
            self.status = message
            if clear:
                self.frame = None

    def _run(self):
        retry_delay = 1
        while not self.stop_event.is_set():
            capture = None
            try:
                self._status('Connecting / waiting for glasses...', clear=True)
                capture = cv2.VideoCapture(
                    self.url, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
                if not capture.isOpened():
                    raise RuntimeError('No readable stream. Start Custom RTMP in the Xiaomi app.')
                first = True
                while not self.stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError('Stream interrupted; waiting for the publisher to return.')
                    with self.lock:
                        self.frame = frame
                        self.received_at = time.monotonic()
                        self.frames_received += 1
                        self.status = 'LIVE'
                        if first:
                            self.connections += 1
                    if first:
                        print(f'Connected: {frame.shape[1]} x {frame.shape[0]}', flush=True)
                        first = False
                    retry_delay = 1
            except (cv2.error, RuntimeError) as error:
                self._status(str(error), clear=True)
                print(str(error), flush=True)
            finally:
                if capture is not None:
                    capture.release()
            if self.stop_event.wait(retry_delay):
                break
            retry_delay = min(10, retry_delay * 2)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=12)


def probe(reader, seconds):
    begin = time.monotonic()
    first_time = last_time = 0.0
    first_count = last_count = 0
    size = None
    while time.monotonic() - begin < seconds:
        frame, received, _, count = reader.latest()
        if frame is not None:
            size = [frame.shape[1], frame.shape[0]]
            if not first_time:
                first_time, first_count = received, count
            last_time, last_count = received, count
        time.sleep(0.02)
    elapsed = last_time - first_time
    print(json.dumps({'resolution': size, 'frames_received': last_count,
                      'observed_decode_fps': round((last_count-first_count)/elapsed, 1) if elapsed > 0 else None,
                      'connections': reader.connections,
                      'probe_seconds': seconds}), flush=True)
    return 0 if size else 1


def preview(reader, keep_awake=True):
    window = 'Xiaomi Glasses - OpenCV Live'
    awake_set = False
    try:
        if os.name == 'nt' and keep_awake:
            # This is scoped to this thread's lifetime, not a persistent power-plan change.
            awake_set = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000003))
            if not awake_set:
                print('Could not request idle-sleep prevention.', flush=True)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1120, 680)
        while True:
            frame, received, status, count = reader.latest()
            if frame is None:
                canvas = np.zeros((630, 1120, 3), dtype=np.uint8)
                cv2.putText(canvas, 'Waiting for live video...', (30, 270),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 230, 230), 2)
                cv2.putText(canvas, status[:95], (30, 320),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (170, 170, 170), 1)
                caption = 'No fresh frames | Restart streaming in Xiaomi app if it has stopped'
            else:
                height, width = frame.shape[:2]
                scale = min(1120 / width, 850 / height)
                canvas = cv2.resize(frame, (round(width * scale), round(height * scale)))
                caption = f'LIVE  {width}x{height} | Frames: {count} | Local frame age: {time.monotonic()-received:.1f}s'
            canvas = cv2.copyMakeBorder(canvas, 0, 52, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(canvas, caption, (12, canvas.shape[0]-30),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (100, 230, 170), 1)
            cv2.putText(canvas, 'Q / Esc: close viewer | No recording | Camera remains controlled by Xiaomi app',
                        (12, canvas.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, .43, (210, 210, 210), 1)
            cv2.imshow(window, canvas)
            if cv2.waitKey(15) & 0xff in (27, ord('q'), ord('Q')):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()
        if awake_set:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=DEFAULT_URL)
    parser.add_argument('--probe-seconds', type=float, default=0,
                        help='Read frames without displaying or saving; exit after this duration.')
    parser.add_argument('--allow-sleep', action='store_true')
    args = parser.parse_args()
    if args.probe_seconds < 0:
        parser.error('--probe-seconds must not be negative')
    reader = LatestFrameReader(args.url).start()
    try:
        if args.probe_seconds:
            return probe(reader, args.probe_seconds)
        preview(reader, keep_awake=not args.allow_sleep)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        reader.close()


if __name__ == '__main__':
    raise SystemExit(main())
