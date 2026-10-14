import copy
import csv
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch

from poultry.common import load_config, read_json
from poultry.data.synthetic import synthetic_cache
from poultry.deployment.checks import doctor
from poultry.deployment.power import integrate
from poultry.evaluation.analysis import boundary_counts
from poultry.evaluation.inference import evaluate_model, load_checkpoint
from poultry.evaluation.report import report
from poultry.experiments import plan_experiments
from poultry.models.temporal import build_model
from poultry.training.train import loss_sum, train


class WorkflowTests(unittest.TestCase):
    def test_validation_report_labels_support_as_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = synthetic_cache(root)
            schema = read_json(cache / "label_schema.json")
            model = build_model(load_config("configs/models/frame.json")["model"], 8,
                                len(schema["actions"]))
            evaluated = evaluate_model(model, cache, "val", output=root / "validation")
            table = report(root / "validation", root / "tables", split="val")
            self.assertEqual(table[0]["evaluation_split"], "val")
            with (root / "tables" / "table5_per_class.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["evaluation_split"] == "val" for row in rows))
            self.assertNotIn("test_frames", rows[0])
            self.assertEqual(sum(int(row["evaluation_frames"]) for row in rows),
                             sum(evaluated["metrics"]["per_class_support"]))

    def test_pilot_plan_keeps_test_split_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = plan_experiments(
                "configs/experiments/pilot.json", "unused_features", temporary
            )
            evaluations = [command for command in plan["commands"] if "evaluate" in command]
            self.assertEqual(len(evaluations), 3)
            for command in evaluations:
                self.assertEqual(command[command.index("--split") + 1], "val")
            training = [command for command in plan["commands"] if "train" in command]
            self.assertEqual(len(training), 3)

    def test_training_resume_and_cache_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = synthetic_cache(root)
            config = load_config("configs/models/frame.json")
            config["model"].update(hidden_dim=16, dropout=0.1)
            config["training"].update(
                epochs=2, learning_rate=0.01, chunk_steps=8, warmup_epochs=0, patience=0
            )
            checkpoint = train(cache, root / "resumed", config, "cpu")
            history = read_json(root / "resumed" / "history.json")
            self.assertLess(history[-1]["train_ce_per_frame"], history[0]["train_ce_per_frame"])
            config["training"]["epochs"] = 4
            train(cache, root / "resumed", config, "cpu", root / "resumed" / "last.pt")
            train(cache, root / "continuous", config, "cpu")
            resumed = torch.load(root / "resumed" / "last.pt", weights_only=True)
            continuous = torch.load(root / "continuous" / "last.pt", weights_only=True)
            for key in resumed["model_state"]:
                torch.testing.assert_close(
                    resumed["model_state"][key], continuous["model_state"][key], atol=0, rtol=0
                )
            model, checkpoint = load_checkpoint(root / "resumed" / "best.pt")
            result = evaluate_model(
                model, cache, "test", output=root / "evaluation", checkpoint=checkpoint
            )
            self.assertEqual(len(result["sequences"]), 1)
            self.assertEqual(len(report(root / "evaluation", root / "table")), 1)
            doctor(cache, checksums=True)
            modified = copy.deepcopy(checkpoint)
            modified["feature_contract_hash"] = "WRONG"
            with self.assertRaises(ValueError):
                evaluate_model(model, cache, "test", checkpoint=modified)

    def test_empty_loss_and_focal(self):
        logits = torch.randn(4, 3, requires_grad=True)
        loss = loss_sum(logits, torch.full((4,), -100))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0)
        self.assertTrue(
            torch.isfinite(loss_sum(logits, torch.tensor([0, 1, 2, -100]), focal_gamma=2))
        )

    def test_boundary_delay_and_power(self):
        counts, matches, total = boundary_counts([0, 0, 0, 1, 1], [0, 0, 1, 1, 1], 2)
        self.assertEqual(counts, (1, 0, 0))
        self.assertEqual(matches[0]["delay_steps"], 1)
        self.assertEqual(total, 1)
        power = integrate(
            [
                {"timestamp": 0, "watts": 10},
                {"timestamp": 1, "watts": 20},
                {"timestamp": 3, "watts": 1},
            ],
            0.5,
            2,
        )
        self.assertEqual(power["joules"], 25)
        self.assertEqual(power["coverage_fraction"], 1)

    def test_zip_traversal_is_rejected(self):
        spec = importlib.util.spec_from_file_location(
            "download_helper", "scripts/download_assets.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../outside.txt", "bad")
            with self.assertRaises(ValueError):
                module.safe_extract(archive, Path(temporary) / "destination")


if __name__ == "__main__":
    unittest.main()
