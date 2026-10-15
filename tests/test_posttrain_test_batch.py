"""Incremental final-test batches reuse receipts and only grow their model set."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from poultry.common import read_json

spec = importlib.util.spec_from_file_location(
    "analyze_overnight_test_batch", "scripts/analyze_overnight_test_batch.py"
)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class PostTrainingTestBatchTests(unittest.TestCase):
    def plan(self):
        return {
            "runs": [
                {"name": "tcn", "seed": 0, "suite": "core"},
                {"name": "tcn", "seed": 1, "suite": "core"},
                {"name": "mamba2", "seed": 0, "suite": "core"},
            ]
        }

    def test_requested_runs_are_explicit_and_seed_filterable(self):
        selected = batch.requested_runs(self.plan(), ["tcn"], seeds=[1])
        self.assertEqual(
            [(run["name"], run["seed"]) for run in selected],
            [("tcn", 1)],
        )
        with self.assertRaisesRegex(ValueError, "Unknown sweep model"):
            batch.requested_runs(self.plan(), ["transformer"])
        with self.assertRaisesRegex(ValueError, "unique"):
            batch.requested_runs(self.plan(), ["tcn", "tcn"])

    def test_all_model_names_uses_frozen_plan_order(self):
        self.assertEqual(batch.all_model_names(self.plan()), ["tcn", "mamba2"])

    def test_batch_plan_allows_only_monotonic_run_growth(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "batch/batch_plan.json"
            identity = {
                "split": "test",
                "device": "cuda",
                "driver_sha256": "old-driver",
                "analyzer_sha256": "old-analyzer",
                "requested_runs": [{"name": "tcn", "seed": 0, "suite": "core"}],
            }
            batch.freeze_batch_plan(path, identity)
            batch.freeze_batch_plan(path, identity)
            self.assertEqual(read_json(path), identity)

            expanded = {
                "split": "test",
                "device": "cuda",
                "driver_sha256": "new-driver",
                "analyzer_sha256": "new-analyzer",
                "requested_runs": [
                    {"name": "tcn", "seed": 0, "suite": "core"},
                    {"name": "mamba2", "seed": 0, "suite": "core"},
                ],
            }
            batch.freeze_batch_plan(path, expanded)
            saved = read_json(path)
            self.assertEqual(saved["requested_runs"], expanded["requested_runs"])
            self.assertEqual(
                saved["selection_expansions"][0]["added_runs"],
                [{"name": "mamba2", "seed": 0, "suite": "core"}],
            )

            reduced = {
                "split": "test",
                "device": "cuda",
                "driver_sha256": "newer-driver",
                "analyzer_sha256": "new-analyzer",
                "requested_runs": [{"name": "mamba2", "seed": 0, "suite": "core"}],
            }
            with self.assertRaisesRegex(ValueError, "only be added"):
                batch.freeze_batch_plan(path, reduced)

            changed_settings = {**expanded, "device": "cpu"}
            with self.assertRaisesRegex(ValueError, "settings remain unchanged"):
                batch.freeze_batch_plan(path, changed_settings)


if __name__ == "__main__":
    unittest.main()
