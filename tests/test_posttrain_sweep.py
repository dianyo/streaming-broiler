"""Post-training sweep analysis must preserve selection and evidence boundaries."""
import importlib.util
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import torch

from poultry.common import load_config, read_json, state_bytes, write_json
from poultry.data.store import load_manifest
from poultry.data.synthetic import synthetic_cache
from poultry.models.temporal import build_model
from poultry.training.train import train

spec = importlib.util.spec_from_file_location(
    "analyze_overnight_sweep", "scripts/analyze_overnight_sweep.py"
)
posttrain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(posttrain)


class PostTrainingSweepTests(unittest.TestCase):
    def fixture(self, root):
        features = synthetic_cache(root / "features")
        manifest = load_manifest(features)
        schema = read_json(features / "label_schema.json")
        config = load_config("configs/models/frame.json")
        config["model"].update(hidden_dim=8)
        config["training"].update(
            epochs=1,
            patience=0,
            warmup_epochs=0,
            chunk_steps=16,
            batch_size=2,
            amp=False,
            seed=0,
            validation_chunk_size=8,
        )
        run_root = root / "sweep" / "core" / "frame_tiny" / "seed0"
        fit = run_root / "fit"
        train(features, fit, config, "cpu")
        model = build_model(config["model"], 8, len(schema["actions"]))
        _, recurrent_state = model.step(torch.zeros(1, 8))
        run = {
            "name": "frame_tiny",
            "family": "frame",
            "suite": "core",
            "seed": 0,
            "temporal_stride": 1,
            "sample_fps": manifest["sample_fps"],
            "features": str(features),
            "run": str(run_root),
            "fit": str(fit),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "one_step_state_bytes_batch1_fp32": state_bytes(recurrent_state),
        }
        plan = {"format_version": 1, "purpose": "synthetic post-training test", "runs": [run]}
        sweep_root = root / "sweep"
        write_json(sweep_root / "sweep_plan.json", plan)
        return sweep_root, run

    def test_validation_analysis_exports_probabilities_errors_and_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sweep_root, _ = self.fixture(root)
            output = root / "posttrain"
            args = Namespace(
                root=sweep_root,
                output=output,
                split="val",
                final_test=False,
                names=None,
                seeds=None,
                device="cpu",
                chunk_size=8,
                eval_batch_size=None,
                qualitative=None,
                qualitative_seed=0,
                raw_root=None,
                cases_per_category=1,
                window_seconds=4,
            )
            result = posttrain.run(args)
            self.assertEqual(result["runs"], 1)
            self.assertEqual(read_json(output / "posttrain_plan.json")["eval_batch_size"], 128)
            self.assertTrue((output / "runs.csv").is_file())
            self.assertTrue((output / "summary.csv").is_file())
            self.assertTrue((output / "per_class.csv").is_file())
            self.assertTrue((output / "transitions.csv").is_file())
            self.assertTrue((output / "error_sequences.csv").is_file())
            self.assertTrue((output / "occlusion_events.csv").is_file())
            self.assertTrue((output / "long_tail.csv").is_file())
            self.assertTrue((output / "quality_comparison.png").is_file())
            evaluation = output / "evaluations/core/frame_tiny/seed0/evaluation"
            analysis = output / "evaluations/core/frame_tiny/seed0/analysis"
            self.assertTrue((evaluation / "evaluation.json").is_file())
            self.assertTrue((analysis / "analysis.json").is_file())
            self.assertTrue(list((evaluation / "predictions").glob("*.npz")))
            # Matching receipts make a repeated analysis read-only with respect to inference.
            self.assertEqual(posttrain.run(args)["runs"], 1)

            # A crash after evaluation can resume analysis without running inference again.
            receipt = output / "evaluations/core/frame_tiny/seed0/receipt.json"
            receipt.unlink()
            with mock.patch.object(
                posttrain,
                "evaluate_model",
                side_effect=AssertionError("inference must be reused"),
            ):
                self.assertEqual(posttrain.run(args)["runs"], 1)

    def test_posttrain_plan_allows_only_compatible_monotonic_growth(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "posttrain_plan.json"
            base = {"split": "val", "device": "cuda", "chunk_size": 256}
            first = {
                **base,
                "generator_sha256": "old",
                "selected_runs": [{"suite": "core", "name": "tcn", "seed": 0}],
            }
            extended = {
                **base,
                "generator_sha256": "new",
                "selected_runs": [
                    {"suite": "core", "name": "tcn", "seed": 0},
                    {"suite": "core", "name": "tcn", "seed": 1},
                ],
            }
            posttrain.reconcile_posttrain_plan(path, first)
            posttrain.reconcile_posttrain_plan(path, extended, allow_growth=True)
            self.assertEqual(read_json(path), extended)
            incompatible = {**extended, "device": "cpu"}
            with self.assertRaisesRegex(ValueError, "selection changed"):
                posttrain.reconcile_posttrain_plan(path, incompatible, allow_growth=True)

    def test_test_split_requires_explicit_frozen_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            sweep_root, run = self.fixture(Path(temporary))
            plan = read_json(sweep_root / "sweep_plan.json")
            with self.assertRaisesRegex(ValueError, "--final-test"):
                posttrain.select_runs(plan, [run["name"]], split="test", final_test=False)
            with self.assertRaisesRegex(ValueError, "explicit --names"):
                posttrain.select_runs(plan, None, split="test", final_test=True)
            selected = posttrain.select_runs(
                plan, [run["name"]], seeds=[0], split="test", final_test=True
            )
            self.assertEqual(len(selected), 1)


if __name__ == "__main__":
    unittest.main()
