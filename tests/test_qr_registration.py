"""Local QR decoding and registration checks; no camera, network, or user QR data."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qr_registration import QRRegistry, decode_qr


def detection(text: str) -> list[dict]:
    return [{"text": text, "points": [[1, 1], [50, 1], [50, 50], [1, 50]]}]


def qr_image(text: str) -> np.ndarray:
    """Encode independent test inputs with OpenCV's QR encoder."""
    modules = cv2.QRCodeEncoder_create().encode(text)
    modules = cv2.copyMakeBorder(modules, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    gray = cv2.resize(modules, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class DecoderTests(unittest.TestCase):
    def test_real_qr_images_preserve_payloads(self):
        payloads = [
            "PLANT-001",
            "Plant 2: Tomato",
            "PLANT-003 | Cucumber",
            "PLANT-004 Pepper",
            "PLANT-005 Basil",
            "نبات ١ - طماطم",
            '{"plant_id":"P06","name":"ريحان","label":"café"}',
            "Plant 7\nGreenhouse A\nRow 2",
            "  Plant 8  ",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                frame = qr_image(payload)
                matches = [item for item in decode_qr(frame) if item["text"] == payload]
                self.assertTrue(matches, "Decoder must preserve the entire QR payload exactly")
                corners = np.asarray(matches[0]["points"])
                self.assertEqual(corners.shape, (4, 2))
                self.assertTrue(np.isfinite(corners).all())
                # Overlay coordinates must refer to the original frame even
                # if a decoder fallback tries a different image resolution.
                self.assertGreater(np.ptp(corners[:, 0]), frame.shape[1] * 0.5)
                self.assertGreater(np.ptp(corners[:, 1]), frame.shape[0] * 0.5)
                self.assertTrue((corners >= 0).all())
                self.assertTrue((corners[:, 0] < frame.shape[1]).all())
                self.assertTrue((corners[:, 1] < frame.shape[0]).all())

    def test_blank_frame_does_not_create_registration_input(self):
        self.assertEqual(decode_qr(np.full((480, 640, 3), 255, dtype=np.uint8)), [])


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "registered_qr_codes.json"
        self.registry = QRRegistry(self.path, expected_count=5)

    def observe(self, text: str, frame: int, when: float, received_at: float | None = None):
        return self.registry.observe(
            detection(text), frame_number=frame,
            received_at=when if received_at is None else received_at, now=when,
        )

    def register(self, text: str, first_frame: int, when: float):
        self.assertEqual(self.observe(text, first_frame, when), [])
        records = self.observe(text, first_frame + 1, when + 0.1)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["text"], text)
        return records[0]

    def test_only_distinct_fresh_frames_confirm_registration(self):
        self.assertEqual(self.observe("P01", 1, 100.0, received_at=98.0), [])
        self.assertEqual(self.observe("P01", 2, 100.1), [])
        self.assertEqual(self.observe("P01", 2, 100.2, received_at=100.1), [])
        registered = self.observe("P01", 3, 100.3)
        self.assertEqual(len(registered), 1)
        self.assertEqual(registered[0]["serial"], 1)
        self.assertTrue(registered[0]["registered_at"])

    def test_confirmation_expires_between_separate_sightings(self):
        self.assertEqual(self.observe("P01", 1, 100.0), [])
        self.assertEqual(self.observe("P01", 2, 102.3), [])
        self.assertEqual(len(self.observe("P01", 3, 102.4)), 1)

    def test_repeated_qr_in_one_frame_is_only_one_confirmation(self):
        repeated = detection("P01") * 3
        self.assertEqual(self.registry.observe(repeated, 1, 100.0, now=100.0), [])
        self.assertEqual(len(self.observe("P01", 2, 100.1)), 1)

    def test_registered_text_survives_reload_and_cannot_register_twice(self):
        text = '{"plant":"ريحان","note":"café"}\n  exact spacing  '
        original = self.register(text, 1, 100.0)
        self.assertEqual(self.observe(text, 3, 100.2), [])
        self.assertEqual(self.observe(text, 4, 100.3), [])
        loaded = QRRegistry(self.path, expected_count=5)
        self.assertEqual(loaded.records, [original])
        self.assertEqual(loaded.expected_count, 5)
        self.assertEqual(loaded.observe(detection(text), 5, 101.0, now=101.0), [])
        self.assertEqual(loaded.observe(detection(text), 6, 101.1, now=101.1), [])
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["records"], [original])

    def test_five_unique_codes_fill_target_and_sixth_is_not_saved(self):
        for index in range(5):
            record = self.register(f"PLANT-{index + 1:03d}", index * 2 + 1, 100.0 + index)
            self.assertEqual(record["serial"], index + 1)
        saved = self.path.read_bytes()
        self.assertEqual(self.observe("PLANT-006", 11, 106.0), [])
        self.assertEqual(self.observe("PLANT-006", 12, 106.1), [])
        self.assertEqual(len(self.registry.records), 5)
        self.assertEqual(self.path.read_bytes(), saved)

    def test_corrupt_registry_is_reported_and_preserved(self):
        damaged = b'{"records": [broken file'
        self.path.write_bytes(damaged)
        with self.assertRaises(ValueError):
            QRRegistry(self.path, expected_count=5)
        self.assertEqual(self.path.read_bytes(), damaged)

    def test_failed_atomic_save_preserves_previous_records_and_can_retry(self):
        first = self.register("P01", 1, 100.0)
        previous_bytes = self.path.read_bytes()
        self.assertEqual(self.observe("P02", 3, 101.0), [])
        with patch("qr_registration.os.replace", side_effect=OSError("simulated storage unavailable")):
            with self.assertRaises(OSError):
                self.observe("P02", 4, 101.1)
        self.assertEqual(self.registry.records, [first])
        self.assertEqual(self.path.read_bytes(), previous_bytes)
        self.assertEqual(QRRegistry(self.path, expected_count=5).records, [first])
        # A later valid frame can recover once storage is writable again.
        recovered = self.observe("P02", 5, 101.2)
        if not recovered:
            recovered = self.observe("P02", 6, 101.3)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["serial"], 2)
        self.assertEqual(recovered[0]["text"], "P02")
        self.assertEqual(len(QRRegistry(self.path, expected_count=5).records), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
