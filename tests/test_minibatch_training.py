import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from poultry.common import IGNORE, digest, load_config, read_json
from poultry.data.store import feature_content_hash, load_manifest, load_sequence, preparation_hash, save_manifest
from poultry.data.synthetic import synthetic_cache
from poultry.training.train import batch_chunk, loss_per_sequence, loss_sum, sequence_batches, train


def varied_cache(root):
    cache = synthetic_cache(root)
    manifest = load_manifest(cache)
    original = next(row for row in manifest["sequences"] if row["split"] == "train")
    arrays = load_sequence(cache, original, features=True)
    for index, length in enumerate((13, 21)):
        row = copy.deepcopy(original)
        row["sequence_id"] += f"_extra{index}"
        row["sequence_file"] = f"sequences/{row['sequence_id']}.npz"
        row["feature_file"] = f"features/{row['sequence_id']}.npy"
        annotations = {name: value[:length] for name, value in arrays.items() if name != "features"}
        np.savez_compressed(cache / row["sequence_file"], **annotations)
        np.save(cache / row["feature_file"], arrays["features"][:length])
        row.update(num_frames=length, native_end_frame=int(annotations["frame_indices"][-1]),
                   sequence_sha256=digest(cache / row["sequence_file"]),
                   feature_sha256=digest(cache / row["feature_file"]))
        manifest["sequences"].append(row)
    manifest["feature_contract"].update(preparation_hash=preparation_hash(manifest),
                                        feature_content_hash=feature_content_hash(manifest))
    save_manifest(cache, manifest)
    return cache


@mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
class MinibatchTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_weighted_and_focal_track_losses_match_independent_gradients(self):
        for weights, gamma in ((None, 0), (torch.tensor([.2, 2., 0., 4.]), 0), (None, 2)):
            with self.subTest(gamma=gamma, weighted=weights is not None):
                torch.manual_seed(17)
                logits = torch.randn(3, 9, 4, requires_grad=True)
                separate = logits.detach().clone().requires_grad_()
                targets = torch.randint(4, (3, 9))
                targets[0, 4:] = IGNORE
                targets[1, ::3] = IGNORE
                targets[2] = IGNORE
                counts = (targets != IGNORE).sum(1).clamp_min(1)
                actual = (loss_per_sequence(logits, targets, weights, gamma) / counts).mean()
                expected = sum(loss_sum(separate[i], targets[i], weights, gamma) / counts[i]
                               for i in range(3)) / 3
                torch.testing.assert_close(actual, expected)
                actual.backward(); expected.backward()
                torch.testing.assert_close(logits.grad, separate.grad)
                self.assertEqual(torch.count_nonzero(logits.grad[targets == IGNORE]).item(), 0)

    def test_batches_visit_every_track_and_padding_never_creates_targets(self):
        rows = [{"sequence_id": str(i), "num_frames": i + 1} for i in range(45)]
        first = sequence_batches(rows, 4, 0)
        self.assertEqual(first, sequence_batches(rows, 4, 0))
        self.assertNotEqual(first, sequence_batches(rows, 4, 1))
        self.assertEqual(sorted(row["sequence_id"] for group in first for row in group),
                         sorted(row["sequence_id"] for row in rows))
        self.assertTrue(all(1 <= len(group) <= 4 for group in first))
        members = [{"features": np.ones((n, 2), dtype=np.float32), "labels": np.zeros(n, dtype=np.int64),
                    "posture_labels": np.ones(n, dtype=np.int64)} for n in (3, 9)]
        x, y, posture, count = batch_chunk(members, 4, 4)
        self.assertEqual(count, 4)
        self.assertTrue(np.all(y[0] == IGNORE) and np.all(posture[0] == IGNORE))
        self.assertTrue(np.all(x[0] == 0))
        np.testing.assert_array_equal(y[1], members[1]["labels"][4:8])

    def config(self, family, epochs=1):
        config = load_config("configs/base.json")
        config["model"] = {"family": family, "hidden_dim": 16, "layers": 1,
                           "heads": 2, "head_dim": 8, "state_dim": 4, "conv_size": 3,
                           "dropout": 0, "max_context": 8, "backend": "reference"}
        config["training"].update(epochs=epochs, patience=0, batch_size=2, chunk_steps=8,
                                   warmup_epochs=0, posture_weight=.2)
        return config

    def test_all_five_train_complete_variable_length_batches(self):
        for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                cache = varied_cache(root)
                config = self.config(family)
                train(cache, root / "fit", config, "cpu")
                entry = read_json(root / "fit/history.json")[0]
                manifest = load_manifest(cache)
                expected = sum(r["num_frames"] for r in manifest["sequences"] if r["split"] == "train")
                self.assertEqual(entry["train_frames"], expected)
                self.assertEqual(entry["train_sequences"], 3)
                self.assertEqual(entry["optimizer_updates"], 2)
                self.assertGreater(entry["train_padding_frames"], 0)
                checkpoint = torch.load(root / "fit/last.pt", weights_only=True)
                self.assertEqual(checkpoint["config"]["training"]["batch_size"], 2)
                self.assertTrue(all(torch.isfinite(value).all() for value in checkpoint["model_state"].values()))

    def test_resume_can_change_batch_size_but_not_optimizer_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, config = varied_cache(root), self.config("frame")
            train(cache, root / "fit", config, "cpu")
            previous_sha = digest(root / "fit/last.pt")
            config["training"].update(epochs=2, batch_size=3)
            train(cache, root / "fit", config, "cpu", root / "fit/last.pt")
            checkpoint = torch.load(root / "fit/last.pt", weights_only=True)
            self.assertEqual([entry["batch_size"] for entry in checkpoint["history"]], [2, 3])
            self.assertEqual(checkpoint["batch_size_changes"], [{"from": 2, "to": 3,
                "starting_epoch": 1, "resume_checkpoint_sha256": previous_sha}])
            bad = copy.deepcopy(config)
            bad["training"]["learning_rate"] *= 2
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                train(cache, root / "fit", bad, "cpu", root / "fit/last.pt")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for native AMP integration")
    def test_cuda_amp_minibatches_and_fp32_validation_all_five_models(self):
        for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                cache = varied_cache(root)
                suffix = "_cuda" if family in {"mamba2", "gated_delta"} else ""
                config = load_config(f"configs/models/{family}{suffix}.json")
                config["training"].update(epochs=1, patience=0, batch_size=3, chunk_steps=16,
                                           amp=True, posture_weight=.2)
                train(cache, root / "fit", config, "cuda")
                entry = read_json(root / "fit/history.json")[0]
                self.assertEqual(entry["optimizer_updates"], 1)
                self.assertEqual(entry["train_frames"], 74)
                self.assertGreater(entry["training_peak_gpu_bytes"], 0)
                self.assertGreater(entry["training_peak_gpu_reserved_bytes"], 0)
                self.assertGreater(entry["train_padding_frames"], 0)
                checkpoint = torch.load(root / "fit/last.pt", map_location="cpu", weights_only=True)
                self.assertTrue(all(torch.isfinite(value).all() for value in checkpoint["model_state"].values()))
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
