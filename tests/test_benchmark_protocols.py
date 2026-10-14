import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from poultry.deployment.benchmark import benchmark
from poultry.deployment.streaming import StreamingPredictor
from poultry.deployment.live import infer_video
from poultry.common import read_json
from poultry.data.synthetic import synthetic_cache
from poultry.feature_extraction.encoders import encoder_precision
from poultry.models.temporal import build_model


class BenchmarkProtocolTests(unittest.TestCase):
    def test_replay_warms_all_shapes_and_resets_before_measurement(self):
        model = build_model({"family": "frame", "hidden_dim": 8}, 4, 3).eval()
        shapes = []
        original = model.forward

        def forward(x, *args, **kwargs):
            shapes.append(tuple(x.shape))
            return original(x, *args, **kwargs)

        model.forward = forward
        with tempfile.TemporaryDirectory() as output:
            report = benchmark(model, 4, 5, [2], output,
                               {"mode": "replay_window", "seconds": 6}, warmup=2)
            self.assertEqual([shape[1] for shape in shapes], list(range(1, 31)) + [1, 2])
            self.assertTrue(all(shape[0] == 1 for shape in shapes))
            self.assertEqual(report["warmup"]["steps"], 30)
            self.assertTrue(report["warmup"]["excluded_from_measurements"])
            self.assertEqual(len(np.load(output + "/latency_2.npy")), 2)
            self.assertEqual(report["execution"]["observations_per_update"], 1)
            self.assertFalse(report["execution"]["future_feature_batching"])
            self.assertFalse(report["execution"]["cudnn_tf32"])
            self.assertFalse(report["execution"]["matmul_tf32"])

    def test_stream_warmup_and_portable_scan_unchanged(self):
        model = build_model({"family": "mamba2", "hidden_dim": 8, "layers": 1,
                             "head_dim": 8, "state_dim": 4, "backend": "mamba_ssm"}, 4, 3).eval()
        with tempfile.TemporaryDirectory() as output:
            report = benchmark(model, 4, 5, [3], output, warmup=2)
            self.assertEqual(report["warmup"]["steps"], 2)
            self.assertEqual(report["execution"]["model_call"], "step")
            self.assertEqual(report["execution"]["scan"], "pytorch_reference_one_frame_recurrence")
            self.assertEqual(report["execution"]["configured_backend"], "mamba_ssm")

    def test_reused_transformer_restores_declared_context(self):
        config = {"family": "transformer", "hidden_dim": 16, "layers": 2,
                  "heads": 2, "max_context": 5}
        model = build_model(config, 4, 3).eval()
        self.assertEqual(len(model.blocks), 2)
        StreamingPredictor(model, 5, {"mode": "cached_window", "seconds": 2})
        self.assertTrue(all(block.mixer.max_context == 10 for block in model.blocks))
        StreamingPredictor(model, 5)
        self.assertTrue(all(block.mixer.max_context == 5 for block in model.blocks))
        StreamingPredictor(model, 5, {"mode": "stream", "transformer_full_history": True})
        self.assertTrue(all(block.mixer.max_context is None for block in model.blocks))
        StreamingPredictor(model, 5)
        self.assertTrue(all(block.mixer.max_context == 5 for block in model.blocks))

    def test_live_heads_use_and_restore_explicit_fp32_math(self):
        class Encoder:
            def __init__(self, config, weights, device):
                self.config, self.weight_fingerprint = config, "fake-unit-test-weights"

            def __call__(self, crops):
                return torch.zeros(len(crops), 4)

        class Capture:
            def isOpened(self):
                return True

            def get(self, key):
                return 5

            def read(self):
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = synthetic_cache(root)
            config = {"model": "fake-unit-test-encoder", "feature_dim": 4}
            checkpoint = {"label_schema": read_json(prepared / "label_schema.json"),
                          "input_dim": 4, "feature_contract": {
                              "encoder": config, "weights_sha256": "fake-unit-test-weights",
                              "sample_fps": 5, "crop_margin": 0.2}}
            model = build_model({"family": "frame", "hidden_dim": 8}, 4, 3).eval()
            seen, original = [], model.step

            def step(*args, **kwargs):
                seen.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
                return original(*args, **kwargs)

            model.step = step
            with encoder_precision(True), patch("poultry.deployment.live.FrozenEncoder", Encoder), \
                    patch("cv2.VideoCapture", return_value=Capture()):
                report = infer_video(prepared, root / "live", model, checkpoint, config, "unused")
                self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
                self.assertTrue(torch.backends.cudnn.allow_tf32)
            self.assertTrue(seen and all(flags == (False, False) for flags in seen))
            self.assertFalse(report["temporal_head_execution"]["matmul_tf32"])
            self.assertFalse(report["temporal_head_execution"]["cudnn_tf32"])
            self.assertEqual(report["selected_track_scope"], "test_split_provided_tracks")
            self.assertGreaterEqual(report["selected_sequence_count"], 1)
            self.assertGreaterEqual(report["mean_observations_per_sampled_frame"], 1)
            self.assertGreaterEqual(report["peak_observations_per_sampled_frame"], 1)
            self.assertGreaterEqual(report["peak_concurrent_temporal_tracks"], 1)


if __name__ == "__main__":
    unittest.main()
