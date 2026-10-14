"""Covered arithmetic counts must be exact where known and never double-count hooks."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from poultry.common import digest, fingerprint, read_json, write_json
from poultry.models.temporal import build_model

spec = importlib.util.spec_from_file_location("profile_operations", "scripts/profile_operations.py")
operations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operations)


class OperationProfileTests(unittest.TestCase):
    def test_linear_known_multiply_accumulate_count(self):
        linear = nn.Linear(3, 4)
        x = torch.ones(2, 3)
        result = operations.count_supported(linear, lambda: linear(x))
        self.assertEqual(result["profiler_supported_flops"], 2 * 2 * 3 * 4)
        self.assertEqual(result["partial_flops_per_invocation"], 48)
        self.assertEqual(result["conv1d_added_flops"], 0)
        self.assertFalse(any("time" in key for key in result))

    def test_grouped_conv_geometry_and_matmul_are_counted_once(self):
        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 2, bias=False)
                self.conv = nn.Conv1d(2, 4, 3, groups=2)
            def forward(self, x):
                return self.conv(self.linear(x).transpose(1, 2))
        head = Head()
        x = torch.ones(1, 8, 3)
        result = operations.count_supported(head, lambda: head(x))
        conv = 2 * (1 * 4 * 6) * 3 * (2 // 2)
        linear = 2 * 8 * 3 * 2
        self.assertEqual(result["conv1d_calls"][0]["mathematical_flops"], conv)
        self.assertEqual(result["partial_flops_per_invocation"], linear + conv)
        partial = operations.merge_conv_counts(500, [
            {"mathematical_flops": 288, "profiler_covered_flops": 144}])
        full = operations.merge_conv_counts(500, [
            {"mathematical_flops": 288, "profiler_covered_flops": 288}])
        self.assertEqual(partial["partial_flops_per_invocation"], 644)
        self.assertEqual(full["partial_flops_per_invocation"], 500)
        self.assertEqual(full["conv1d_added_flops"], 0)

    def test_malformed_receipt_changed_source_and_checkpoint_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"fixture checkpoint")
            task = {"id": "main/frame/seed0/train", "output": str(root), "command": ["fixture"]}
            source = {"source.py": "source SHA"}
            plan = {"contract_hash": "frozen", "contract": {"source": source}}
            receipt = {"contract_hash": "frozen", "task_hash": fingerprint(task),
                       "artifacts": {str(checkpoint): digest(checkpoint)}}
            self.assertEqual(operations.validate_training_receipt(plan, task, receipt, source), str(checkpoint))
            with self.assertRaisesRegex(ValueError, "source changed"):
                operations.validate_training_receipt(plan, task, receipt, {"source.py": "changed"})
            with self.assertRaisesRegex(ValueError, "Malformed"):
                operations.validate_training_receipt(plan, task, {}, source)
            checkpoint.write_bytes(b"changed checkpoint")
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                operations.validate_training_receipt(plan, task, receipt, source)

    def test_small_temporal_heads_emit_eleven_count_rows_with_verified_atomic_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint_paths = {}
            schema = {"actions": ["a", "b", "c"], "postures": []}
            configs = {
                "frame": {"family": "frame", "layers": 0},
                "tcn": {"family": "tcn", "layers": 1, "kernel_size": 3},
                "transformer": {"family": "transformer", "layers": 1, "heads": 2, "max_context": 16},
                "mamba2": {"family": "mamba2", "layers": 1, "expand": 2, "head_dim": 8,
                           "state_dim": 8, "conv_size": 3, "backend": "reference"},
                "gated_delta": {"family": "gated_delta", "layers": 1, "heads": 2, "head_dim": 8,
                                "value_expand": 2, "conv_size": 3, "backend": "reference"},
            }
            plan = {"contract_hash": "SYNTHETIC_ONLY", "contract": {"feature_contract_hash": "fixture"}}
            write_json(root / "research_manifest.json", plan)
            for family, config in configs.items():
                config.update(hidden_dim=16, dropout=0)
                model = build_model(config, 8, 3)
                checkpoint = root / "main" / family / "seed0" / "fit" / "best.pt"
                checkpoint.parent.mkdir(parents=True)
                torch.save({"model_config": config, "model_state": model.state_dict(), "input_dim": 8,
                            "label_schema": schema, "config": {"training": {"posture_weight": 0}},
                            "feature_contract_hash": "fixture", "feature_contract": {"sample_fps": 5}}, checkpoint)
                checkpoint_paths[family] = str(checkpoint)
                write_json(root / "receipts" / f"main/{family}/seed0/train.json", {"fixture": True})
            pool = torch.randn(7, 8)
            with patch.object(operations, "collect_inputs", return_value=(
                plan, checkpoint_paths, pool, {"sequence_id": "SYNTHETIC_FIXTURE", "feature_sha256": "fixture"}
            )):
                result = operations.profile_operations(root, root / "counts")
            self.assertEqual(len(result["rows"]), 11)
            self.assertTrue(result["cpu_speed_not_measured"])
            self.assertTrue(result["hardware_flops_not_measured"])
            transformer = [r for r in result["rows"] if r["family"] == "transformer" and r["history_before_current"] == 1000]
            bounded = next(r for r in transformer if not r["protocol_config"].get("transformer_full_history"))
            full = next(r for r in transformer if r["protocol_config"].get("transformer_full_history"))
            self.assertGreater(full["state_bytes"], bounded["state_bytes"])
            self.assertGreater(full["partial_flops_per_invocation"], bounded["partial_flops_per_observation"])
            proof = read_json(root / "counts" / "operations_manifest.json")
            for name, sha in proof["files_sha256"].items():
                self.assertEqual(digest(root / "counts" / name), sha)
            self.assertTrue((root / "counts" / "operation_counts.csv").read_text().startswith("family,parameters,"))


if __name__ == "__main__":
    unittest.main()
