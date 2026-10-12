import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from poultry.data.store import load_sequence
from poultry.data.synthetic import synthetic_cache
from poultry.feature_extraction.encoders import FrozenEncoder, crop_rgb
from poultry.feature_extraction.extract import extract
from poultry.tracking.export import export_tracking


class FakeVideo:
    def __init__(self, path):
        self.index = 0

    def isOpened(self):
        return True

    def get(self, property):
        return {1: 5, 2: 10, 3: 10, 4: 40}[property]

    def read(self):
        if self.index == 40:
            return False, None
        image = np.full((10, 10, 3), self.index, dtype=np.uint8)
        self.index += 1
        return True, image

    def release(self):
        pass


FAKE_CV2 = types.SimpleNamespace(
    VideoCapture=FakeVideo,
    CAP_PROP_FPS=1,
    CAP_PROP_FRAME_WIDTH=2,
    CAP_PROP_FRAME_HEIGHT=3,
    CAP_PROP_FRAME_COUNT=4,
    COLOR_BGR2RGB=5,
    cvtColor=lambda image, code: image[:, :, ::-1].copy(),
)


class FakeEncoder:
    def __init__(self, config, weights, device):
        self.weight_fingerprint = "FIXTURE_WEIGHTS"

    def __call__(self, crops):
        return torch.tensor([[float(crop[0, 0, 0])] * 8 for crop in crops])


class InterfaceTests(unittest.TestCase):
    def test_feature_video_alignment_with_generated_decoder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = synthetic_cache(root / "fixture")
            with (
                patch.dict("sys.modules", {"cv2": FAKE_CV2}),
                patch("poultry.feature_extraction.extract.FrozenEncoder", FakeEncoder),
            ):
                manifest = extract(
                    prepared,
                    root / "extracted",
                    {"feature_dim": 8},
                    "unused_fixture",
                    device="cpu",
                    batch_size=7,
                )
            for row in manifest["sequences"]:
                arrays = load_sequence(root / "extracted", row, features=True)
                np.testing.assert_array_equal(arrays["features"][:, 0], arrays["frame_indices"])
                self.assertEqual(len(arrays["labels"]), len(arrays["features"]))

    def test_mot_export_coordinates_and_frame_base(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            synthetic_cache(root / "fixture")
            with patch.dict("sys.modules", {"cv2": FAKE_CV2}):
                records = export_tracking(root / "fixture" / "raw_fixture", root / "mot")
            self.assertEqual(len(records), 3)
            gt = next((root / "mot" / "gt").rglob("gt.txt")).read_text().splitlines()[0].split(",")
            self.assertEqual(int(gt[0]), 1)
            np.testing.assert_allclose([float(v) for v in gt[2:6]], [1, 1, 5, 5])

    def test_encoder_requires_local_weights_and_crop_geometry(self):
        with self.assertRaises(FileNotFoundError):
            FrozenEncoder({"backend": "huggingface"}, "/no/local/weights/for/offline/test")
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        crop = crop_rgb(image, [0.25, 0.25, 0.75, 0.75], margin=0)
        self.assertEqual(crop.shape, (50, 100, 3))


if __name__ == "__main__":
    unittest.main()
