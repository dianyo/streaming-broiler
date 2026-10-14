"""Measured reports keep model variants and reset controls distinct."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from poultry.common import read_json, write_json
from poultry.deployment.live import compare_predictions
from poultry.evaluation.report import report


class ReportIdentityTests(unittest.TestCase):
    def test_class_rows_distinguish_oracle_controls_and_model_sizes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for hidden in (64, 256):
                for oracle in (None, 2.0):
                    value = {
                        "split": "test", "feature_contract_hash": "same-cache",
                        "split_hash": "same-split", "sample_fps": 5,
                        "model": {"family": "mamba2", "parameters": hidden * 10,
                                  "config": {"hidden_dim": hidden, "layers": 2}},
                        "protocol": {"mode": "stream"},
                        "training_config": {"seed": 0, "loss": "weighted"},
                        "oracle_occlusion_reset_seconds": oracle,
                        "label_schema": {"actions": ["walk", "eat"]},
                        "metrics": {**{key: 80 for key in (
                            "macro_f1", "accuracy", "edit", "segment_f1_10",
                            "segment_f1_25", "segment_f1_50")},
                            "per_class_f1": [75, 85], "per_class_support": [10, 20]},
                    }
                    write_json(root / f"h{hidden}-oracle{oracle}" / "evaluation.json", value)
            output = root / "tables"
            report(root, output)
            with (output / "table5_per_class.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            identities = {(json.loads(row["model_config"])["hidden_dim"],
                           row["oracle_occlusion_reset_seconds"]) for row in rows}
            self.assertEqual(identities, {(64, ""), (64, "2.0"), (256, ""), (256, "2.0")})
            self.assertTrue(all(json.loads(row["training_controls"]) == {"loss": "weighted"}
                                for row in rows))

    def test_efficiency_curves_never_join_sizes_protocol_options_or_stream_lengths(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.axes import Axes
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            measurements = []
            for hidden in (64, 256):
                for probability in (0.1, 0.2):
                    for seconds in (2, 8):
                        for length in (100, 500):
                            measurements.append({
                                "model": {"family": "mamba2", "parameters": hidden * 10,
                                          "config": {"hidden_dim": hidden, "layers": 2}},
                                "protocol": {"mode": "periodic_reset", "seconds": seconds,
                                             "fixture_option": probability},
                                "stream_length": length, "state_bytes": hidden,
                                "mean_latency_ms": hidden / 100,
                                "p50_latency_ms": 1, "p95_latency_ms": 2, "fps": 100,
                                "peak_gpu_allocated_bytes": 1000, "peak_process_rss_bytes": 2000,
                                "power_watts": None, "energy_joules_per_frame": None,
                            })
            write_json(root / "benchmark.json", {"measurements": measurements,
                       "scope": "temporal_head_only", "hardware_label": "fixture-gpu",
                       "provenance": {}})
            curves = []
            original = Axes.plot
            def capture(ax, x, y, *args, **kwargs):
                curves.append((list(x), list(y), kwargs.get("label", "")))
                return original(ax, x, y, *args, **kwargs)
            output = root / "tables"
            with patch.object(Axes, "plot", capture):
                report(root, output, plots=True)
            # Two metrics, each with eight stream-size curves and eight context curves.
            self.assertEqual(len(curves), 32)
            stream = [row for row in curves if row[0] == [100, 500]]
            context = [row for row in curves if row[0] == [2, 8]]
            self.assertEqual(len(stream), 16)
            self.assertEqual(len(context), 16)
            self.assertEqual(len({label for _, _, label in stream}), 8)
            self.assertEqual(len({label for _, _, label in context}), 8)
            for x, y, label in curves:
                self.assertEqual(len(x), 2)
                self.assertEqual(y[0], y[1])
                self.assertIn("hidden_dim=", label)
                self.assertIn("params", label)
                self.assertIn("fixture_option=", label)
            with (output / "table3_streaming.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({json.loads(row["model_config"])["hidden_dim"] for row in rows},
                             {64, 256})
            self.assertEqual(len(list(output.glob("*state_bytes.png"))), 2)


class PredictionComparisonTests(unittest.TestCase):
    def compare(self, reference_probabilities, candidate_probabilities):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        reference, candidate = root / "reference", root / "candidate"
        for path in (reference, candidate):
            (path / "predictions").mkdir(parents=True)
        ref = np.array(reference_probabilities, dtype=np.float64)
        np.savez(reference / "predictions" / "track.npz", probabilities=ref,
                 predicted=ref.argmax(-1), frame_indices=np.arange(len(ref)))
        np.savez(candidate / "predictions" / "track.npz",
                 probabilities=np.array(candidate_probabilities), frame_indices=np.arange(len(ref)))
        write_json(reference / "evaluation.json", {"sequences": [{"sequence_id": "track",
                   "prediction_file": "predictions/track.npz"}]})
        output = root / "comparison.json"
        result = compare_predictions(reference, candidate, output)
        self.assertEqual(read_json(output), result)
        return root, result

    def test_near_tie_numerically_passes_but_reports_changed_decision_and_margin(self):
        root, result = self.compare([[.5002, .4998], [.8, .2]], [[.4998, .5002], [.8, .2]])
        self.assertTrue(result["passes"])
        self.assertFalse(result["decision_equivalent"])
        self.assertEqual(result["n_changed_decisions"], 1)
        self.assertEqual(result["label_agreement"], .5)
        self.assertAlmostEqual(result["max_ref_margin_among_changes"], .0004)
        self.assertIn("reported separately", result["acceptance_rule"])
        sequence = result["sequences"][0]
        self.assertTrue(sequence["passes_tolerance"])
        self.assertFalse(sequence["decision_equivalent"])
        # A report discloses agreement even when its numerical pass is true.
        measured = root / "measured"
        write_json(measured / "comparison.json", result)
        report(measured, root / "tables")
        with (root / "tables" / "table6_prediction_comparison.csv").open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["passes"], "True")
        self.assertEqual(row["decision_equivalent"], "False")
        self.assertEqual(row["label_agreement"], "0.5")

    def test_high_margin_flip_fails_numerical_tolerance(self):
        _, result = self.compare([[.8, .2]], [[.2, .8]])
        self.assertFalse(result["passes"])
        self.assertFalse(result["decision_equivalent"])
        self.assertAlmostEqual(result["max_ref_margin_among_changes"], .6)

    def test_identical_decisions_have_no_changed_margin(self):
        _, result = self.compare([[.8, .2]], [[.8001, .1999]])
        self.assertTrue(result["passes"])
        self.assertTrue(result["decision_equivalent"])
        self.assertEqual(result["n_changed_decisions"], 0)
        self.assertEqual(result["label_agreement"], 1)
        self.assertIsNone(result["max_ref_margin_among_changes"])


if __name__ == "__main__":
    unittest.main()
