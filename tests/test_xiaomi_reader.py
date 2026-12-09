import importlib.util
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np

source = Path(__file__).resolve().parents[1] / 'src/Xiaomi Live Receiver/xiaomi_opencv.py'
spec = importlib.util.spec_from_file_location('viewer', source)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)
captures = []

class FakeCapture:
    def __init__(self, *args):
        self.index = len(captures)
        self.calls = 0
        self.released = False
        captures.append(self)
    def isOpened(self):
        return True
    def read(self):
        time.sleep(.01)
        self.calls += 1
        if self.index == 0 and self.calls > 2:
            return False, None
        return True, np.zeros((10, 20, 3), dtype=np.uint8)
    def release(self):
        self.released = True

with patch.object(viewer.cv2, 'VideoCapture', FakeCapture):
    reader = viewer.LatestFrameReader().start()
    try:
        deadline = time.monotonic() + 4
        while reader.connections < 2 and time.monotonic() < deadline:
            time.sleep(.02)
        assert reader.connections == 2, 'Did not reconnect after interruption'
        frame, _, _, count = reader.latest()
        assert frame.shape == (10, 20, 3) and count >= 3
        frame[:] = 255
        assert not reader.latest()[0].any(), 'Caller mutated shared frame'
    finally:
        reader.close()
    assert all(c.released for c in captures), 'Capture not released'
    assert not reader.thread.is_alive(), 'Reader did not stop'
    with reader.lock:
        reader.received_at = time.monotonic() - 4
    assert reader.latest()[0] is None, 'Stale frame still returned'
print('PASS: reconnect, frame isolation, stale-frame suppression and cleanup')
