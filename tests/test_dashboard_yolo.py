"""CPU-only YOLO dashboard adapter checks; no checkpoint is deserialized.

Models and prediction tensors are fakes. Files are temporary placeholders; no
camera, server, CUDA operation, downloaded weight, or user scan is involved.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dashboard_detector
import dashboard_server
from dashboard_detector import DashboardDetector
from yolo_leaf_detector import YOLOLeafDetector


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def detach(self):
        return self

    def tolist(self):
        return deepcopy(self.values)


def predictions(boxes, classes, confidences, inference_ms=7.25):
    return SimpleNamespace(
        boxes=SimpleNamespace(xyxy=FakeTensor(boxes), cls=FakeTensor(classes), conf=FakeTensor(confidences)),
        speed={"inference": inference_ms},
    )


def fake_model(result=None, *, names=None, task="detect"):
    return SimpleNamespace(
        task=task, names={0: "healthy", 1: "unhealthy"} if names is None else names,
        predict=Mock(return_value=[] if result is None else [result]),
    )


def configuration():
    return {
        "stream_url": "rtsp://127.0.0.1:8554/live/glasses", "port": 8765,
        "completion_mode": "manual", "preview_fps": 15, "qr_interval_seconds": .2,
        "fresh_frame_seconds": 1.5, "analysis_display_seconds": 4., "jpeg_quality": 82,
        "model": {"engine": "yolo", "weights": "models/leaf-health/best.pt", "device": "cpu",
                  "precision": "fp32", "imgsz": 640, "confidence": .25, "iou": .7, "max_det": 100},
    }


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.weights = Path(self.temporary.name) / "fake-local-checkpoint.pt"
        self.weights.write_bytes(b"Only an injected fake model may use this placeholder.")
        self.frame = np.zeros((100, 200, 3), dtype=np.uint8)
        self.frame[0, 0] = (11, 22, 33)

    def detector(self, model, **options):
        return YOLOLeafDetector(self.weights, device="cpu", model=model, **options)

    def test_two_classes_keep_native_subpixel_coordinates_confidence_and_forward_options(self):
        model = fake_model(predictions([[10.25, 20.5, 60.75, 70.5], [110, 5, 199, 99]], [0., 1.], [.81, .93]))
        detector = self.detector(model, imgsz=512, confidence=.4, iou=.55, max_det=17, precision="fp32")
        original = self.frame.copy()
        result = detector.predict(self.frame)
        by_status = {item["status"]: item for item in result["detections"]}
        self.assertEqual(set(by_status), {"healthy", "unhealthy"})
        self.assertEqual(by_status["healthy"]["box"], [10.25, 20.5, 60.75, 70.5])
        self.assertEqual(by_status["unhealthy"]["box"], [110., 5., 199., 99.])
        self.assertAlmostEqual(by_status["healthy"]["score"], .81)
        self.assertAlmostEqual(by_status["unhealthy"]["score"], .93)
        self.assertEqual(result["counts"], {"healthy": 1, "unhealthy": 1})
        self.assertEqual(result["inference_ms"], 7.25)
        self.assertGreaterEqual(result["pipeline_ms"], 0)
        model.predict.assert_called_once()
        args, kwargs = model.predict.call_args
        self.assertTrue(np.array_equal(args[0], original), "The model must receive native BGR pixels")
        self.assertTrue(np.array_equal(self.frame, original))
        for key, expected in {"imgsz": 512, "conf": .4, "iou": .55, "max_det": 17,
                              "device": "cpu", "quantize": None, "verbose": False}.items():
            self.assertEqual(kwargs[key], expected)

    def test_coordinates_are_clipped_to_native_image_bounds(self):
        model = fake_model(predictions([[-5, -7, 220, 120]], [1.], [.8]))
        result = self.detector(model).predict(self.frame)
        self.assertEqual(result["detections"][0]["box"], [0., 0., 200., 100.])

    def test_malformed_unknown_and_below_threshold_predictions_are_suppressed(self):
        valid_box = [10, 20, 50, 60]
        cases = [
            (valid_box, 0., .8),
            ([30, 20, 10, 60], 0., .8),
            ([10, 20, 10, 60], 0., .8),
            ([float("nan"), 20, 50, 60], 0., .8),
            ([10, float("inf"), 50, 60], 0., .8),
            ([250, 150, 300, 200], 0., .8),
            (valid_box, 2., .8),
            (valid_box, .5, .8),
            (valid_box, float("nan"), .8),
            (valid_box, 0., float("nan")),
            (valid_box, 0., -.1),
            (valid_box, 0., 1.1),
            (valid_box, 0., .24),
        ]
        model = fake_model(predictions([item[0] for item in cases], [item[1] for item in cases], [item[2] for item in cases]))
        result = self.detector(model, confidence=.25).predict(self.frame)
        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["counts"], {"healthy": 1, "unhealthy": 0})

    def test_empty_results_and_missing_boxes_are_valid_zero_detections(self):
        for result in (None, SimpleNamespace(boxes=None, speed={"inference": 2.})):
            with self.subTest(result=result):
                value = self.detector(fake_model(result)).predict(self.frame)
                self.assertEqual(value["detections"], [])
                self.assertEqual(value["counts"], {"healthy": 0, "unhealthy": 0})

    def test_missing_or_empty_checkpoint_fails_before_prediction(self):
        for name, contents in (("missing.pt", None), ("empty.pt", b"")):
            path = self.weights.parent / name
            if contents is not None:
                path.write_bytes(contents)
            model = fake_model()
            with self.subTest(name=name), self.assertRaises((ValueError, FileNotFoundError)):
                YOLOLeafDetector(path, device="cpu", model=model)
            model.predict.assert_not_called()

    def test_wrong_class_names_mapping_or_model_task_fail_clearly(self):
        models = [fake_model(names={0: "unhealthy", 1: "healthy"}),
                  fake_model(names={0: "leaf"}), fake_model(names={0: "Healthy", 1: "Unhealthy"}),
                  fake_model(names={0: "healthy", 1: "unhealthy", 2: "other"}),
                  fake_model(task="segment")]
        for model in models:
            with self.subTest(names=model.names, task=model.task), self.assertRaises(ValueError) as failure:
                self.detector(model)
            self.assertTrue(str(failure.exception))
            model.predict.assert_not_called()


class DashboardRoutingTests(unittest.TestCase):
    def test_yolo_engine_constructs_only_yolo_adapter_and_predicts_once_without_prompts(self):
        cfg = configuration()
        expected = {"detections": [{"box": [1, 2, 20, 25], "status": "healthy", "score": .9}],
                    "counts": {"healthy": 1, "unhealthy": 0}, "inference_ms": 3., "pipeline_ms": 4.}
        adapter = Mock(predict=Mock(return_value=deepcopy(expected)))
        with patch.object(dashboard_detector, "YOLOLeafDetector", return_value=adapter) as constructor, \
                patch.object(dashboard_detector, "GroundingDetector", side_effect=AssertionError("G-DINO must not be constructed")) as grounding:
            wrapper = DashboardDetector(cfg)
            frame = np.full((40, 80, 3), 77, dtype=np.uint8)
            result = wrapper.predict(frame)
        constructor.assert_called_once()
        grounding.assert_not_called()
        adapter.predict.assert_called_once()
        self.assertEqual(adapter.predict.call_args.kwargs, {})
        self.assertTrue(np.array_equal(adapter.predict.call_args.args[0], frame))
        self.assertIsNot(adapter.predict.call_args.args[0], frame)
        self.assertEqual(result["detections"], expected["detections"])
        self.assertEqual(result["counts"], expected["counts"])


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.package = self.base / "package"
        self.weights = self.package / "models" / "leaf-health" / "best.pt"
        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b"Not a real model; configuration checks only.")
        self.config_file = self.base / "external_config.json"
        root_patch = patch.object(dashboard_server, "ROOT", self.package)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def load(self, cfg):
        self.config_file.write_text(json.dumps(cfg), encoding="utf-8")
        return dashboard_server.load_config(self.config_file)

    def test_yolo_config_resolves_weights_relative_to_package_and_needs_no_grounding_prompts(self):
        cfg = self.load(configuration())
        self.assertEqual(Path(cfg["model"]["weights"]).resolve(), self.weights.resolve())
        self.assertEqual(cfg["model"]["engine"], "yolo")
        self.assertNotIn("classification", cfg)

    def test_invalid_yolo_settings_are_rejected(self):
        changes = {"engine": "unknown", "confidence": float("nan"), "iou": -1,
                   "imgsz": 0, "max_det": True, "precision": "unknown"}
        for key, value in changes.items():
            cfg = configuration()
            cfg["model"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load(cfg)

    def test_missing_empty_or_noncheckpoint_weights_are_rejected(self):
        for name, contents in (("missing.pt", None), ("empty.pt", b""), ("wrong.txt", b"placeholder")):
            candidate = self.package / name
            if contents is not None:
                candidate.write_bytes(contents)
            cfg = configuration()
            cfg["model"]["weights"] = name
            with self.subTest(name=name), self.assertRaises((ValueError, FileNotFoundError)):
                self.load(cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
