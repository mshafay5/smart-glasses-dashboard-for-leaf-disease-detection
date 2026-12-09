"""Offline preparation checks for the explicitly requested same-image YOLO trial.

All images and annotations are synthetic fixtures in temporary folders. These
tests do not construct a model, use CUDA, download weights, or start a server.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from dataset_annotation_server import AnnotationStore, CLASSES
from train_yolo_overfit import build_train_args, prepare_dataset


def digest(data):
    return hashlib.sha256(data).hexdigest()


def files_with_contents(root):
    return {path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / "original annotation"
        (self.source / "images").mkdir(parents=True)
        self.run = self.base / "intentional overfit run"
        self.frame_ids = ["p1_f000000", "p2_f000012", "p1_f000024", "p2_f000036", "p1_f000048"]
        frames = []
        for index, frame_id in enumerate(self.frame_ids):
            image = np.full((80, 100, 3), (index * 37, 100 + index * 20, 180 - index * 20), dtype=np.uint8)
            image[20:50, 10:50] = (30, 150, 30)
            self.assertTrue(cv2.imwrite(str(self.source / "images" / f"{frame_id}.jpg"), image))
            frames.append({"id": frame_id, "filename": f"{frame_id}.jpg",
                           "video": frame_id.split("_")[0] + ".mp4", "frame_index": index * 12,
                           "timestamp_seconds": index / 2, "sequence_seconds": index / 2,
                           "timestamp_estimated": False, "width": 100, "height": 80})
        self.catalog = {"schema_version": 1, "created_at": "2026-10-01T12:00:00Z",
                        "sampling_fps": 2, "classes": CLASSES,
                        "videos": [{"filename": "p1.mp4", "sha256": "a" * 64},
                                   {"filename": "p2.mp4", "sha256": "b" * 64}],
                        "frames": frames}
        (self.source / "dataset.json").write_text(json.dumps(self.catalog, indent=2), encoding="utf-8")
        self.store = AnnotationStore(self.source)
        self.boxes = [
            {"id": "healthy-a", "class_id": 0, "x": 10, "y": 20, "width": 40, "height": 30},
            {"id": "unhealthy-b", "class_id": 1, "x": 70, "y": 60, "width": 30, "height": 20},
        ]
        self.store.save(self.frame_ids[0], {"revision": 0, "status": "reviewed", "boxes": self.boxes})
        self.store.save(self.frame_ids[1], {"revision": 0, "status": "reviewed", "boxes": [], "confirmed_empty": True})
        self.store.save(self.frame_ids[2], {"revision": 0, "status": "draft", "boxes": [self.boxes[0]]})
        self.store.save(self.frame_ids[3], {"revision": 0, "status": "skipped", "boxes": [self.boxes[1]]})

    def prepare(self):
        return prepare_dataset(self.source, self.run)

    def test_only_reviewed_frames_are_exported_with_valid_two_class_labels(self):
        manifest = self.prepare()
        images = self.run / "dataset" / "images"
        labels = self.run / "dataset" / "labels"
        expected = set(self.frame_ids[:2])
        self.assertEqual({path.stem for path in images.iterdir() if path.is_file()}, expected)
        self.assertEqual({path.stem for path in labels.glob("*.txt")}, expected)
        self.assertEqual((labels / f"{self.frame_ids[1]}.txt").read_bytes(), b"",
                         "A reviewed intentional background image needs its empty label file")
        rows = [(int(parts[0]), *map(float, parts[1:])) for parts in
                (line.split() for line in (labels / f"{self.frame_ids[0]}.txt").read_text().splitlines())]
        self.assertEqual(len(rows), 2)
        self.assertEqual([row[0] for row in rows], [0, 1])
        for actual, expected_coordinates in zip(rows, ((.3, .4375, .4, .375), (.85, .875, .3, .25))):
            self.assertEqual(len(actual), 5)
            for value, expected_value in zip(actual[1:], expected_coordinates):
                self.assertAlmostEqual(value, expected_value, places=8)
                self.assertTrue(0 <= value <= 1)
        self.assertEqual({frame["id"] for frame in manifest["frames"]}, expected)
        self.assertTrue(all(frame["status"] == "reviewed" for frame in manifest["frames"]))

    def test_train_validation_and_test_intentionally_resolve_to_the_exact_same_images(self):
        manifest = self.prepare()
        config_path = self.run / "dataset" / "dataset.yaml"
        config = yaml.safe_load(config_path.read_text("utf-8"))
        self.assertEqual(config["train"], config["val"])
        self.assertEqual(config["train"], config["test"])
        directory = Path(config["train"])
        if not directory.is_absolute():
            directory = Path(config.get("path", config_path.parent)) / directory
        self.assertEqual(directory.resolve(), (self.run / "dataset" / "images").resolve())
        self.assertEqual({path.stem for path in directory.glob("*.jpg")}, set(self.frame_ids[:2]))
        names = config["names"]
        if isinstance(names, list):
            names = dict(enumerate(names))
        self.assertEqual({int(key): value for key, value in names.items()}, {0: "healthy", 1: "unhealthy"})
        self.assertEqual(manifest["split_policy"], "intentional_same_images")
        self.assertEqual(Path(manifest["dataset_yaml"]).resolve(), config_path.resolve())

    def test_original_sources_stay_unchanged_and_snapshot_keeps_exact_saved_work(self):
        original = files_with_contents(self.source)
        self.prepare()
        self.assertEqual(files_with_contents(self.source), original)
        for name in ("dataset.json", "annotations.json"):
            self.assertEqual((self.run / "snapshots" / name).read_bytes(), original[name][0])
        for frame_id in self.frame_ids[:2]:
            source_image = self.source / "images" / f"{frame_id}.jpg"
            copied_image = self.run / "dataset" / "images" / f"{frame_id}.jpg"
            self.assertEqual(copied_image.read_bytes(), source_image.read_bytes())

    def test_provenance_covers_source_revision_boxes_frame_identity_and_counts(self):
        manifest = self.prepare()
        persisted = json.loads((self.run / "provenance.json").read_text("utf-8"))
        self.assertEqual(persisted, manifest)
        for key, expected in {"total": 5, "reviewed": 2, "draft": 1, "skipped": 1,
                              "unreviewed": 1, "healthy": 1, "unhealthy": 1}.items():
            self.assertEqual(manifest["counts"][key], expected)
        boxed = next(frame for frame in manifest["frames"] if frame["id"] == self.frame_ids[0])
        self.assertEqual(boxed["boxes"], self.boxes)
        self.assertEqual(boxed["revision"], 1)
        self.assertEqual(boxed["video"], "p1.mp4")
        self.assertEqual(boxed["frame_index"], 0)
        self.assertEqual(boxed["timestamp_seconds"], 0)
        empty = next(frame for frame in manifest["frames"] if frame["id"] == self.frame_ids[1])
        self.assertTrue(empty["confirmed_empty"])
        # Exact source hashes make the snapshot auditable without accepting
        # a later edit of the source annotations as the training ground truth.
        self.assertEqual(manifest["source_dataset_sha256"], digest((self.source / "dataset.json").read_bytes()))
        self.assertEqual(manifest["source_annotations_sha256"], digest((self.source / "annotations.json").read_bytes()))
        for frame in manifest["frames"]:
            self.assertEqual(frame["image_sha256"], digest((self.run / frame["image"]).read_bytes()))
            self.assertEqual(frame["label_sha256"], digest((self.run / frame["label"]).read_bytes()))
        self.assertEqual({frame["id"] for frame in manifest["excluded_frames"]}, set(self.frame_ids[2:]))

    def test_existing_run_is_never_overwritten(self):
        self.prepare()
        previous = files_with_contents(self.run)
        with self.assertRaises((ValueError, FileExistsError)):
            self.prepare()
        self.assertEqual(files_with_contents(self.run), previous)

    def test_preexisting_unrelated_output_is_preserved(self):
        self.run.mkdir()
        sentinel = self.run / "important-user-file.txt"
        sentinel.write_text("Do not overwrite existing work.", encoding="utf-8")
        previous = files_with_contents(self.run)
        with self.assertRaises((ValueError, FileExistsError)):
            self.prepare()
        self.assertEqual(files_with_contents(self.run), previous)

    def test_no_reviewed_frames_cannot_become_a_training_dataset(self):
        for frame_id in self.frame_ids[:2]:
            self.store.save(frame_id, {"revision": 1, "status": "draft", "boxes": []})
        original = files_with_contents(self.source)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.run / "dataset" / "dataset.yaml").exists())
        self.assertEqual(files_with_contents(self.source), original)

    def test_training_configuration_preserves_explicit_run_parameters_without_model_construction(self):
        self.prepare()
        dataset_yaml = self.run / "dataset" / "dataset.yaml"
        args = build_train_args(dataset_yaml, self.run, epochs=7, batch=2, imgsz=320, device="cpu")
        self.assertEqual(Path(args["data"]).resolve(), dataset_yaml.resolve())
        self.assertEqual(args["epochs"], 7)
        self.assertEqual(args["batch"], 2)
        self.assertEqual(args["imgsz"], 320)
        self.assertEqual(args["device"], "cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
