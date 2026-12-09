"""Local closed-class YOLO leaf inference for the dashboard's trained detector."""
from __future__ import annotations

from contextlib import ExitStack
import math
import os
from pathlib import Path
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NAMES = {0: 'healthy', 1: 'unhealthy'}


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _rows(value):
    """Accept CPU/tensor result arrays without making assumptions about row validity."""
    if value is None:
        return []
    try:
        if hasattr(value, 'cpu'):
            value = value.cpu()
        if hasattr(value, 'tolist'):
            value = value.tolist()
        return value if isinstance(value, (list, tuple)) else []
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return []


class YOLOLeafDetector:
    """One worker owns this local model; model injection enables GPU-free tests.

    Injected models implement task/names and predict() but skip Torch and
    Ultralytics initialization. Checkpoint and class validation still apply.
    Input is native uint8 BGR; output boxes stay in native image coordinates.
    """

    def __init__(self, weights, device='cuda', imgsz=640, confidence=.25,
                 iou=.7, max_det=100, precision='fp32', *, model=None):
        self.weights = Path(weights).expanduser().resolve()
        if (self.weights.suffix.lower() != '.pt' or not self.weights.is_file()
                or self.weights.stat().st_size <= 0):
            raise ValueError('Supply an existing, nonempty local .pt leaf detector checkpoint.')
        if device not in ('cuda', 'cpu'):
            raise ValueError('Select cuda or cpu for the trained leaf detector.')
        if precision not in ('fp32', 'fp16') or (device == 'cpu' and precision != 'fp32'):
            raise ValueError('Use fp32 or fp16 on CUDA; CPU requires fp32.')
        if type(imgsz) is not int or not 32 <= imgsz <= 2048 or imgsz % 32:
            raise ValueError('YOLO image size must be a multiple of 32 from 32 to 2048.')
        if (not _finite(confidence) or not 0 < confidence <= 1
                or not _finite(iou) or not 0 < iou <= 1):
            raise ValueError('YOLO confidence and IoU must be finite values greater than zero and at most one.')
        if type(max_det) is not int or not 1 <= max_det <= 1000:
            raise ValueError('YOLO max_det must be an integer from 1 to 1000.')
        self.device, self.imgsz, self.precision = device, imgsz, precision
        self.confidence, self.iou, self.max_det = confidence, iou, max_det
        self.torch = None
        self._callbacks = None
        self._downloads = None
        if model is None:
            settings_dir = ROOT / 'models' / 'yolo-overfit' / 'settings'
            settings_dir.mkdir(parents=True, exist_ok=True)
            os.environ['YOLO_CONFIG_DIR'] = str(settings_dir)
            os.environ['YOLO_AUTOINSTALL'] = 'false'
            os.environ['YOLO_OFFLINE'] = 'true'
            import torch
            torch.set_num_threads(4)
            from ultralytics import settings

            disabled = {key: False for key in ('sync', 'wandb', 'comet', 'clearml', 'mlflow',
                                              'dvc', 'raytune', 'tensorboard', 'neptune', 'hub')
                        if key in settings}
            settings.update(disabled)
            self.torch = torch
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable; CPU fallback is not automatic.')
            from ultralytics import YOLO
            from ultralytics.utils import callbacks, downloads

            self._callbacks, self._downloads = callbacks, downloads
            with self._local_only():
                model = YOLO(str(self.weights), task='detect')
            if model.__class__.__name__ != 'YOLO':
                raise ValueError('Use a normal closed-class YOLO detection model, not YOLOE or YOLOWorld.')
        self._validate_model(model)
        self.model = model
        if self.torch is not None:
            self.model.to(self.device)
            self._synchronize()

    @staticmethod
    def _validate_model(model):
        if getattr(model, 'task', None) != 'detect':
            raise ValueError('The checkpoint must be a detection model.')
        names = getattr(model, 'names', None)
        if isinstance(names, (list, tuple)):
            names = dict(enumerate(names))
        if (not isinstance(names, dict) or any(type(key) is not int for key in names)
                or names != EXPECTED_NAMES):
            raise ValueError('The checkpoint must have exactly class 0: healthy and class 1: unhealthy.')

    def _local_only(self):
        stack = ExitStack()
        if self._callbacks is not None:
            stack.enter_context(patch.object(self._callbacks, 'add_integration_callbacks', lambda instance: None))
        if self._downloads is not None:
            def local_asset(file, *args, **kwargs):
                candidate = Path(file).expanduser().resolve()
                if candidate != self.weights or not candidate.is_file() or candidate.stat().st_size <= 0:
                    raise RuntimeError('Only the supplied local checkpoint may be loaded; downloads are disabled.')
                return str(candidate)
            stack.enter_context(patch.object(self._downloads, 'attempt_download_asset', local_asset))
        return stack

    def _synchronize(self):
        if self.torch is not None and self.device == 'cuda':
            self.torch.cuda.synchronize()

    def predict(self, frame_bgr):
        import numpy as np
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3
                or frame_bgr.shape[2] != 3 or not frame_bgr.size or frame_bgr.dtype != np.uint8):
            raise ValueError('Expected a nonempty uint8 BGR image with three channels.')
        self._validate_model(self.model)
        self._synchronize()
        started = time.perf_counter()
        frozen = frame_bgr.copy()
        height, width = frozen.shape[:2]
        with self._local_only():
            results = self.model.predict(
                frozen, imgsz=self.imgsz, conf=self.confidence, iou=self.iou, max_det=self.max_det,
                device=self.device, quantize=16 if self.precision == 'fp16' else None,
                rect=False, verbose=False, save=False, save_txt=False, save_crop=False,
                show=False, stream=False, augment=False, agnostic_nms=False)
        self._synchronize()
        result = results[0] if isinstance(results, (list, tuple)) and results else None
        boxes = getattr(result, 'boxes', None)
        detections = []
        if boxes is not None:
            for coordinates, score, class_id in zip(_rows(getattr(boxes, 'xyxy', None)),
                                                      _rows(getattr(boxes, 'conf', None)),
                                                      _rows(getattr(boxes, 'cls', None))):
                if (not isinstance(coordinates, (list, tuple)) or len(coordinates) != 4
                        or not all(_finite(value) for value in coordinates)
                        or not _finite(score) or not self.confidence <= score <= 1
                        or not _finite(class_id) or class_id not in (0, 1)):
                    continue
                x1, y1, x2, y2 = coordinates
                if x2 <= x1 or y2 <= y1:
                    continue
                clipped = [max(0., min(float(width), x1)), max(0., min(float(height), y1)),
                           max(0., min(float(width), x2)), max(0., min(float(height), y2))]
                if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                    continue
                class_id = int(class_id)
                status = EXPECTED_NAMES[class_id]
                detections.append({'box': clipped, 'status': status, 'score': float(score),
                                   'label': status, 'evidence': {'source': 'trained_yolo',
                                   'class_id': class_id, 'class_name': status, 'score': float(score)}})
                if len(detections) >= self.max_det:
                    break
        speed = getattr(result, 'speed', None)
        inference = speed.get('inference') if isinstance(speed, dict) else None
        timing_available = _finite(inference) and inference >= 0
        return {'detections': detections, 'counts': {
                    status: sum(detection['status'] == status for detection in detections)
                    for status in ('healthy', 'unhealthy')},
                'inference_ms': float(inference) if timing_available else 0.,
                'inference_timing_available': timing_available,
                'pipeline_ms': (time.perf_counter() - started) * 1000,
                'engine': 'yolo', 'device': self.device, 'precision': self.precision,
                'imgsz': self.imgsz, 'model': self.weights.name}
