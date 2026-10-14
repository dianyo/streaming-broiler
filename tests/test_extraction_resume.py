import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from poultry.common import load_config, read_json
from poultry.data.store import load_sequence, verify_feature_contract
from poultry.feature_extraction.extract import extract
from poultry.preprocessing.prepare import prepare


class MeanEncoder:
    config = {"feature_dim": 3, "model": "TEST_CROP_MEAN"}
    weight_fingerprint = "TEST_WEIGHTS"

    def __call__(self, crops):
        return torch.tensor(np.array([crop.mean(axis=(0, 1)) for crop in crops]),
                            dtype=torch.float32)


class ExtractionResumeTests(unittest.TestCase):
    def fixture(self, root):
        raw = root / "raw"
        (raw / "annotations").mkdir(parents=True)
        (raw / "videos").mkdir()
        for number in range(3):
            stem = f"{number:03d}_2_29_1920_001_1_05"
            writer = cv2.VideoWriter(str(raw / "videos" / f"{stem}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 25, (32, 32))
            self.assertTrue(writer.isOpened())
            with (raw / "annotations" / f"{stem}.csv").open("w", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(["frame", "track", "x1", "y1", "x2", "y2",
                               "actions_ground", "postures_ground"])
                for frame in range(40):
                    writer.write(np.full((32, 32, 3), [frame * 3, number * 70, 150],
                                         dtype=np.uint8))
                    invalid = frame == 10
                    rows.writerow([frame, number, .1, .1, .1 if invalid else .7, .7,
                                   "Out_Of_Sight" if invalid else "Eat", "Standing"])
            writer.release()
        config = load_config("configs/data.json")
        config.update(min_sequence_seconds=.2)
        config["split"]["protocol"] = "group"
        prepared = root / "prepared"
        prepare(raw, prepared, config, load_config("configs/labels.json"))
        return raw, prepared

    def run_extract(self, prepared, output, raw, **kwargs):
        return extract(prepared, output, MeanEncoder.config, "unused", raw,
                       device="cpu", batch_size=3, frozen_encoder=MeanEncoder(), **kwargs)

    def test_interrupted_resume_reuses_verified_videos_and_matches_fresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, prepared = self.fixture(root)
            actual_capture = cv2.VideoCapture
            opened = []

            def fail_second(path):
                opened.append(Path(path).name)
                return actual_capture("/missing/video") if len(opened) == 2 else actual_capture(path)

            with patch("cv2.VideoCapture", side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, "Cannot open"):
                    self.run_extract(prepared, root / "resumed", raw)
            state = read_json(root / "resumed" / "extraction_state.json")
            self.assertEqual(len(state["completed_videos"]), 1)
            completed = next(iter(state["completed_videos"]))
            opened.clear()

            def track_open(path):
                opened.append(Path(path).stem)
                return actual_capture(path)

            with patch("cv2.VideoCapture", side_effect=track_open):
                resumed = self.run_extract(prepared, root / "resumed", raw, resume=True)
            self.assertNotIn(completed, opened)
            fresh = self.run_extract(prepared, root / "fresh", raw)
            self.assertEqual(verify_feature_contract(root / "resumed", resumed),
                             verify_feature_contract(root / "fresh", fresh))
            for row in resumed["sequences"]:
                arrays = load_sequence(root / "resumed", row, features=True)
                np.testing.assert_array_equal(arrays["features"][~arrays["crop_valid"]], 0)
            with self.assertRaises(FileExistsError):
                self.run_extract(prepared, root / "resumed", raw)
            # The exact input identity is checked before completed artifacts are trusted.
            with self.assertRaisesRegex(ValueError, "inputs/encoder/batch size"):
                extract(prepared, root / "resumed", MeanEncoder.config, "unused", raw,
                        "cpu", batch_size=4, frozen_encoder=MeanEncoder(), resume=True)
            feature = root / "resumed" / resumed["sequences"][0]["feature_file"]
            with feature.open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "Corrupt resumed features"):
                self.run_extract(prepared, root / "resumed", raw, resume=True)

    def test_grab_retrieve_and_read_decode_identical_sampled_crops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, prepared = self.fixture(root)
            fast = self.run_extract(prepared, root / "grab", raw)
            actual_capture = cv2.VideoCapture

            class ReadOnlyCapture:
                def __init__(self, path):
                    self.capture = actual_capture(path)

                def isOpened(self):
                    return self.capture.isOpened()

                def get(self, option):
                    return self.capture.get(option)

                def read(self):
                    return self.capture.read()

                def release(self):
                    self.capture.release()

            with patch("cv2.VideoCapture", side_effect=ReadOnlyCapture):
                slow = self.run_extract(prepared, root / "read", raw)
            self.assertEqual(verify_feature_contract(root / "grab", fast),
                             verify_feature_contract(root / "read", slow))


if __name__ == "__main__":
    unittest.main()
