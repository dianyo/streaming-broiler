import tempfile
import unittest
import copy
from pathlib import Path

import numpy as np
import torch

from poultry.common import digest, load_config
from poultry.data.store import (feature_content_hash, load_manifest, load_sequence,
                                preparation_hash, save_manifest)
from poultry.data.synthetic import synthetic_cache
from poultry.evaluation.inference import (check_chunked_equivalence,
                                          check_replay_equivalence,
                                          check_segmented_equivalence,
                                          check_sequence_batch_equivalence,
                                          evaluate_model, predict_sequence)
from poultry.models.temporal import build_model


class ChunkedInferenceTests(unittest.TestCase):
    def test_evaluator_batches_complete_tracks_and_preserves_metrics(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            cache = synthetic_cache(Path(temporary) / "features")
            manifest = load_manifest(cache)
            source = next(row for row in manifest["sequences"] if row["split"] == "val")
            arrays = load_sequence(cache, source, features=True)
            for index, length in enumerate((13, 27)):
                row = copy.deepcopy(source)
                row["sequence_id"] += f"_batch{index}"
                row["sequence_file"] = f"sequences/{row['sequence_id']}.npz"
                row["feature_file"] = f"features/{row['sequence_id']}.npy"
                annotations = {
                    name: value[:length]
                    for name, value in arrays.items()
                    if name != "features"
                }
                np.savez_compressed(cache / row["sequence_file"], **annotations)
                np.save(cache / row["feature_file"], arrays["features"][:length])
                row.update(
                    num_frames=length,
                    native_end_frame=int(annotations["frame_indices"][-1]),
                    sequence_sha256=digest(cache / row["sequence_file"]),
                    feature_sha256=digest(cache / row["feature_file"]),
                )
                manifest["sequences"].append(row)
            manifest["feature_contract"].update(
                preparation_hash=preparation_hash(manifest),
                feature_content_hash=feature_content_hash(manifest),
            )
            save_manifest(cache, manifest)
            model = build_model(
                {"family": "mamba2", "hidden_dim": 16, "layers": 2,
                 "head_dim": 8, "state_dim": 4, "backend": "reference"},
                8,
                3,
                2,
            ).eval()
            separate = evaluate_model(model, cache, "val", chunk_size=8)
            batched = evaluate_model(
                model, cache, "val", chunk_size=8, sequence_batch_size=3
            )
            for key in ("metrics", "posture_metrics"):
                self.assertEqual(separate[key]["confusion"], batched[key]["confusion"])
                self.assertEqual(separate[key]["per_sequence"], batched[key]["per_sequence"])
                for metric in (
                    "accuracy", "macro_f1", "macro_f1_present", "edit",
                    "segment_f1_10", "segment_f1_25", "segment_f1_50",
                ):
                    self.assertAlmostEqual(separate[key][metric], batched[key][metric], places=10)
            execution = batched["accuracy_execution"]
            self.assertEqual(execution["path"], "batched_causal_stateful_chunks")
            self.assertEqual(execution["sequence_batch_size"], 3)
            self.assertEqual(execution["max_active_batch_sequences"], 3)
            self.assertGreater(execution["trailing_padding_frames"], 0)
            self.assertTrue(execution["step_parity"]["passed"])

    def test_independent_variable_length_sequences_batch_across_all_families(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(11)
        members = [
            {
                "features": rng.normal(size=(length, 8)).astype("float32"),
                "timestamps": np.arange(length) / 5,
            }
            for length in (5, 17, 33)
        ]
        for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
            with self.subTest(family=family):
                config = {
                    "family": family,
                    "hidden_dim": 16,
                    "layers": 2,
                    "heads": 2,
                    "head_dim": 8,
                    "state_dim": 4,
                    "conv_size": 3,
                    "max_context": 11,
                    "dropout": 0,
                    "backend": "reference",
                }
                model = build_model(config, 8, 4, 2).eval()
                checked = check_sequence_batch_equivalence(model, members, chunk_size=8)
                self.assertTrue(checked["passed"])
                self.assertEqual(checked["lengths"], [5, 17, 33])

    def test_actual_default_widths_context_boundaries_and_both_heads(self):
        torch.set_num_threads(1)
        for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
            with self.subTest(family=family):
                torch.manual_seed(7)
                config = load_config(f"configs/models/{family}.json")["model"]
                model = build_model(config, 32, 7, 3).eval()
                length = 303 if family == "transformer" else 131
                features = np.random.default_rng(7).normal(size=(length, 32)).astype("float32")
                for chunk in (64, 127):
                    checked = check_chunked_equivalence(model, features, chunk)
                    self.assertTrue(checked["passed"])

    def test_probabilities_metrics_and_provenance_match(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            cache = synthetic_cache(root)
            for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
                with self.subTest(family=family):
                    config = load_config(f"configs/models/{family}.json")["model"]
                    model = build_model(config, 8, 3, 2).eval()
                    step = evaluate_model(model, cache, "val")
                    chunks = evaluate_model(model, cache, "val", chunk_size=7)
                    self.assertEqual(step["metrics"], chunks["metrics"])
                    self.assertEqual(chunks["accuracy_execution"]["path"], "causal_stateful_chunks")
                    self.assertTrue(chunks["accuracy_execution"]["step_parity"]["passed"])
                    for mode in ("periodic_reset", "random_reset", "replay_window"):
                        protocol = {"mode": mode, "seconds": 0.6, "probability": 0.3}
                        a = evaluate_model(model, cache, "val", protocol)
                        b = evaluate_model(model, cache, "val", protocol, chunk_size=7)
                        self.assertEqual(a["metrics"], b["metrics"])
                        self.assertEqual(a["posture_metrics"], b["posture_metrics"])
                        self.assertEqual(b["accuracy_execution"]["path"],
                                         "independent_replay_window_batches" if mode == "replay_window"
                                         else "independent_reset_span_batches")
                    a = evaluate_model(model, cache, "val", oracle_occlusion_reset_seconds=0.4)
                    b = evaluate_model(model, cache, "val", oracle_occlusion_reset_seconds=0.4,
                                       chunk_size=7)
                    self.assertEqual(a["metrics"], b["metrics"])
                    self.assertEqual(a["posture_metrics"], b["posture_metrics"])

    def test_replay_all_frames_with_short_prefix_and_full_window(self):
        torch.set_num_threads(1)
        for family in ("tcn", "transformer", "mamba2", "gated_delta"):
            config = load_config(f"configs/models/{family}.json")["model"]
            model = build_model(config, 8, 3, 2).eval()
            arrays = {"features": np.random.default_rng(0).normal(size=(43, 8)).astype("float32"),
                      "timestamps": np.arange(43) / 5, "labels": np.zeros(43)}
            parity = check_replay_equivalence(model, arrays, 7, 40, every_frame=True)
            self.assertEqual(len(parity["checked_frame_indices"]), 43)
            original = predict_sequence(model, arrays, 5, {"mode": "replay_window", "seconds": 8})
            batch = predict_sequence(model, arrays, 5, {"mode": "replay_window", "seconds": 8},
                                     chunk_size=7)
            for key in original:
                np.testing.assert_allclose(original[key], batch[key], atol=2e-4, rtol=2e-4)

    def test_all_reset_protocols_oracle_edges_rng_and_final_state(self):
        torch.set_num_threads(1)
        arrays = {"features": np.random.default_rng(7).normal(size=(303, 8)).astype("float32"),
                  "timestamps": np.arange(303) / 5, "labels": np.zeros(303, dtype=int)}
        arrays["labels"][4:7] = 5
        for start, end in ((20, 23), (50, 55), (80, 90), (154, 156), (290, 303)):
            arrays["labels"][start:end] = 4
        arrays["timestamps"][155:] += 1
        protocols = [{"mode": "periodic_reset", "steps": 1},
                     *({"mode": "periodic_reset", "seconds": seconds} for seconds in (2, 8, 30)),
                     *({"mode": "random_reset", "probability": probability, "seed": seed}
                       for seed, probability in ((0, 0), (0, 1), (0, 0.15), (123, 0.15)))]
        for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
            torch.manual_seed(7)
            config = {"family": family, "hidden_dim": 16, "layers": 2, "heads": 2,
                      "head_dim": 8, "state_dim": 4, "max_context": 5, "dropout": 0.1}
            model = build_model(config, 8, 7, 3).eval()
            for protocol in protocols:
                with self.subTest(family=family, protocol=protocol):
                    parity = check_segmented_equivalence(model, arrays, 5, protocol, "bird-A", 64)
                    self.assertTrue(parity["final_state_checked"])
            for threshold in (0, 0.6, 1.0, 2.0):
                with self.subTest(family=family, oracle_seconds=threshold):
                    check_segmented_equivalence(model, arrays, 5, {"mode": "stream"}, "bird-A",
                                                 64, threshold, {4, 5})
            for mode in ("periodic_reset", "random_reset"):
                protocol = {"mode": mode, "seconds": 2, "probability": 0.15, "seed": 123}
                with self.subTest(family=family, oracle_combined=mode):
                    check_segmented_equivalence(model, arrays, 5, protocol, "bird-B", 64, 1, {4, 5})
            if family == "transformer":
                check_segmented_equivalence(model, arrays, 5, {"mode": "cached_window", "seconds": 2},
                                             "bird-A", 64)

    def test_bad_inputs_rejected(self):
        model = build_model({"family": "frame", "hidden_dim": 8}, 4, 3).eval()
        arrays = {"features": np.zeros((4, 4)), "timestamps": np.arange(4),
                  "labels": np.zeros(4, dtype=int)}
        for size in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                predict_sequence(model, arrays, 5, chunk_size=size)
        arrays["timestamps"] = np.zeros(4)
        with self.assertRaises(ValueError):
            predict_sequence(model, arrays, 5, chunk_size=2)

    def test_only_full_oracle_track_resets_allow_timestamp_restart(self):
        model = build_model({"family": "mamba2", "hidden_dim": 8, "layers": 1,
                             "head_dim": 8, "state_dim": 4}, 4, 3).eval()
        arrays = {"features": np.ones((3, 4), dtype="float32"),
                  "timestamps": np.array([0., 2., 1.]), "labels": np.array([2, 2, 0])}
        check_segmented_equivalence(model, arrays, 5, {"mode": "stream"}, "bird", 2, 0.5, {2})
        with self.assertRaises(ValueError):
            check_segmented_equivalence(model, arrays, 5, {"mode": "periodic_reset", "steps": 1},
                                         "bird", 2)


if __name__ == "__main__":
    unittest.main()
