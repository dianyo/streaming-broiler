"""A quality-only suite has no systems measurements, but its report is complete."""
import csv
import tempfile
import unittest
from pathlib import Path

from poultry.common import load_config, read_json
from poultry.data.synthetic import synthetic_cache
from poultry.evaluation.inference import evaluate_model
from poultry.evaluation.report import report
from poultry.experiments import _artifacts
from poultry.models.temporal import build_model


class EmptyReportTablesTests(unittest.TestCase):
    def test_quality_only_report_has_header_only_systems_csv_and_valid_receipt_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = synthetic_cache(root / "fixture")
            schema = read_json(cache / "label_schema.json")
            model = build_model(load_config("configs/models/frame.json")["model"], 8,
                                len(schema["actions"]))
            evaluated = root / "weighted_loss" / "frame" / "seed0" / "stream" / "evaluation"
            evaluate_model(model, cache, "test", output=evaluated)
            output = root / "tables"
            rows = report(root / "weighted_loss", output, plots=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(read_json(output / "report_manifest.json")["efficiency_rows"], [])
            with (output / "table3_streaming.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertIn("state_bytes", reader.fieldnames)
                self.assertIn("mean_latency_ms", reader.fieldnames)
                self.assertEqual(list(reader), [])
            for name in ("table1_dataset.csv", "table4_device.csv"):
                with (output / name).open() as handle:
                    reader = csv.DictReader(handle)
                    self.assertTrue(reader.fieldnames)
                    self.assertEqual(list(reader), [])
            self.assertEqual(list(output.glob("stream_scaling_*.png")), [])
            self.assertTrue(list(output.glob("error_timeline_*.png")))
            artifacts = _artifacts({"kind": "report", "output": str(output)})
            self.assertIn(str(output / "table3_streaming.csv"), artifacts)


if __name__ == "__main__":
    unittest.main()
