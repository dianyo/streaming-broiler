import copy
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from poultry.common import digest, fingerprint, load_config, read_json, write_json
from poultry.data.store import load_manifest, verify_feature_contract
from poultry.data.synthetic import synthetic_cache
from poultry.evaluation.inference import evaluate_model
from poultry.experiments import _artifacts, _digest_input, _input_hashes, source_contract
from poultry.models.temporal import build_model

SPEC = importlib.util.spec_from_file_location("deployment_packager", "scripts/package_deployment.py")
PACKAGER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGER)


class DeploymentPackageTests(unittest.TestCase):
    def fixture(self, temporary):
        torch.set_num_threads(1)
        root = Path(temporary)
        project = root / "project"
        shutil.copytree("src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
        (project / "scripts").mkdir()
        for name in ("run_research.py", "record_power.py"):
            shutil.copyfile(Path("scripts") / name, project / "scripts" / name)
        shutil.copyfile("pyproject.toml", project / "pyproject.toml")
        legal = project / "third_party" / "big-broiler-dataset"
        legal.mkdir(parents=True)
        (legal / "LICENSE").write_text("Acquired fixture license content; not a real dataset license\n")
        (legal / "README.md").write_text("Acquired fixture citation: @article{fixture}\n")
        cache = synthetic_cache(root / "fixture")
        manifest, schema = load_manifest(cache), read_json(cache / "label_schema.json")
        encoder = root / "encoder.json"
        weights = root / "encoder_weights"
        weights.mkdir()
        (weights / "model.bin").write_bytes(b"SYNTHETIC unused encoder fixture")
        configuration = {"backend": "fixture", "model": "SYNTHETIC", "feature_dim": 8}
        write_json(encoder, configuration)
        manifest["feature_contract"]["encoder"] = configuration
        manifest["feature_contract"]["weights_sha256"] = _digest_input(weights)
        write_json(cache / "manifest.json", manifest)
        feature_hash = verify_feature_contract(cache, manifest)
        split_hash = fingerprint(manifest["split_definition"])
        research = root / "research"
        tasks, configs, train_ids = [], {}, []
        protocol = research / "frozen_configs" / "stream.json"
        write_json(protocol, {"mode": "stream"})
        for family in PACKAGER.FAMILIES:
            config = load_config(f"configs/models/{family}.json")
            config["model"].update(hidden_dim=8, layers=0 if family == "frame" else 1,
                                    heads=2, head_dim=4, state_dim=2, dropout=0.0,
                                    max_context=8)
            config["training"].update(epochs=1, patience=0, seed=0, amp=False)
            config_path = research / "frozen_configs" / "main" / family / "seed0.json"
            write_json(config_path, config)
            configs[family] = config_path
            torch.manual_seed(0)
            model = build_model(config["model"], 8, len(schema["actions"])).eval()
            validation = evaluate_model(model, cache, "val")
            core = ("macro_f1", "accuracy", "edit", "segment_f1_10", "segment_f1_25", "segment_f1_50")
            validation_metrics = {key: validation["metrics"][key] for key in core}
            checkpoint = {
                "format_version": 1, "model_state": model.state_dict(),
                "optimizer_state": {"fixture_tensor": torch.tensor([1.0])},
                "model_config": config["model"], "config": config,
                "input_dim": 8, "label_schema": schema, "feature_contract_hash": feature_hash,
                "feature_contract": manifest["feature_contract"], "split_hash": split_hash,
                "dataset_version": manifest["dataset_version"],
                "training_frame_counts": [0] * len(schema["actions"]),
                "epoch": 0, "best_score": validation_metrics["macro_f1"], "stale_epochs": 0,
                "history": [{"epoch": 0, "validation": validation_metrics, "fixture": True}],
                "provenance": {"fixture": True},
            }
            fit = research / "main" / family / "seed0" / "fit"
            fit.mkdir(parents=True)
            for name in ("best.pt", "last.pt"):
                torch.save(checkpoint, fit / name)
            write_json(fit / "history.json", checkpoint["history"])
            write_json(fit / "best_validation.json", {**validation, "selected_epoch": 0, "fixture": True})
            write_json(fit / "training_summary.json", {"epochs_completed": 1, "fixture": True})
            write_json(fit / "run.json", {"fixture": True})
            train_id = f"main/{family}/seed0/train"
            train_ids.append(train_id)
            tasks.append({"id": train_id, "kind": "train", "stage": "main_train", "command": [],
                          "output": str(fit), "dependencies": [], "inputs": [str(config_path)],
                          "config": config, "feature_contract_hash": feature_hash, "split_hash": split_hash})
            destination = research / "main" / family / "seed0" / "stream" / "evaluation"
            evaluate_model(model, cache, "test", output=destination, checkpoint=checkpoint)
            tasks.append({"id": f"main/{family}/seed0/stream/evaluate", "kind": "evaluate",
                          "stage": "main_test", "command": [], "output": str(destination),
                          "dependencies": [train_id], "inputs": [str(fit / "best.pt"), str(protocol)],
                          "feature_contract_hash": feature_hash, "split_hash": split_hash,
                          "split": "test", "expected_sequences": 1})
        contract = {"spec": {"seeds": [0, 1, 2], "models": {name: str(path) for name, path in configs.items()}},
                    "features": str(cache), "manifest_sha256": digest(cache / "manifest.json"),
                    "feature_contract_hash": feature_hash, "source": source_contract(project),
                    "python": sys.executable, "project": str(project), "device": "cpu",
                    "tasks_hash": fingerprint(tasks),
                    "config_sha256": {str(path): digest(path) for path in research.rglob("*.json")},
                    "end_to_end_inputs": {str(encoder): digest(encoder), str(weights): _digest_input(weights)}}
        plan = {"format_version": 1, "frozen_at": "fixed-synthetic-fixture", "contract": contract,
                "contract_hash": fingerprint(contract), "training_tasks": train_ids, "tasks": tasks}
        write_json(research / "research_manifest.json", plan)
        receipts = self.receipts(research, plan)
        self.gate(research, plan, receipts)
        return root, project, research, encoder, weights, plan

    def receipts(self, research, plan):
        receipts = {}
        for task in plan["tasks"]:
            receipt = {"contract_hash": plan["contract_hash"], "task_hash": fingerprint(task),
                       "inputs": _input_hashes(task, receipts), "artifacts": _artifacts(task),
                       "completed_at": "fixed-fixture", "elapsed_seconds": 0.0}
            write_json(research / "receipts" / (task["id"] + ".json"), receipt)
            receipts[task["id"]] = receipt
        return receipts

    def gate(self, research, plan, receipts):
        write_json(research / "final_test_gate.json", {
            "contract_hash": plan["contract_hash"], "opened_at": "fixed-fixture",
            "training_receipt_hashes": {name: fingerprint(receipts[name]) for name in plan["training_tasks"]}})

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_deterministic_offline_package_prunes_only_optimizer_and_runs_parity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, _, research, encoder, weights, _ = self.fixture(temporary)
            first, second = root / "package_a", root / "package_b"
            for destination in (first, second):
                PACKAGER.package_deployment(research, destination, encoder, weights,
                                            max_sequences=1, max_frames=12, archive=True)
            self.assertEqual(digest(first / "manifest.json"), digest(second / "manifest.json"))
            self.assertEqual(digest(str(first) + ".tar.gz"), digest(str(second) + ".tar.gz"))
            manifest = read_json(first / "manifest.json")
            self.assertEqual(manifest["selection_seed"], 0)
            self.assertEqual(set(manifest["models"]), set(PACKAGER.FAMILIES))
            self.assertFalse(manifest["jetson"]["on_device_measurements"])
            self.assertEqual(manifest["samples"][0]["frames"], 12)
            original = torch.load(research / "main" / "frame" / "seed0" / "fit" / "best.pt", weights_only=True)
            packaged = torch.load(first / "models" / "frame.pt", weights_only=True)
            self.assertNotIn("optimizer_state", packaged)
            PACKAGER.equal_tree({key: value for key, value in original.items() if key != "optimizer_state"}, packaged)
            report = root / "parity.json"
            completed = subprocess.run([sys.executable, str(first / "verify_package.py"),
                                        "--device", "cpu", "--output", str(report)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(read_json(report)["passes"])
            self.assertEqual(len(read_json(report)["checks"]), 5)
            (first / "encoder" / "weights" / "model.bin").write_bytes(b"mutated payload")
            invalid = subprocess.run([sys.executable, str(first / "verify_package.py"), "--hashes-only"],
                                     capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("SHA256 mismatch", invalid.stderr)

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_missing_receipt_and_changed_frozen_source_reject_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, project, research, encoder, weights, _ = self.fixture(temporary)
            receipt = research / "receipts" / "main" / "frame" / "seed0" / "stream" / "evaluate.json"
            original_receipt = receipt.read_bytes()
            receipt.unlink()
            with self.assertRaisesRegex(ValueError, "receipt"):
                PACKAGER.package_deployment(research, root / "missing", encoder, weights)
            self.assertFalse((root / "missing").exists())
            receipt.write_bytes(original_receipt)
            with (project / "src" / "poultry" / "common.py").open("a") as stream:
                stream.write("\n# changed frozen fixture source\n")
            with self.assertRaisesRegex(ValueError, "Source changed"):
                PACKAGER.package_deployment(research, root / "changed", encoder, weights)
            self.assertFalse((root / "changed").exists())

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_valid_receipts_cannot_hide_inconsistent_checkpoint_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, _, research, encoder, weights, plan = self.fixture(temporary)
            for name in ("best.pt", "last.pt"):
                path = research / "main" / "frame" / "seed0" / "fit" / name
                checkpoint = torch.load(path, weights_only=True)
                checkpoint["feature_contract"] = copy.deepcopy(checkpoint["feature_contract"])
                checkpoint["feature_contract"]["weights_sha256"] = "wrong header inside otherwise consistent receipt"
                torch.save(checkpoint, path)
            receipts = self.receipts(research, plan)
            self.gate(research, plan, receipts)
            with self.assertRaisesRegex(ValueError, "Checkpoint header/contract mismatch"):
                PACKAGER.package_deployment(research, root / "inconsistent", encoder, weights)
            self.assertFalse((root / "inconsistent").exists())

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_receipted_prediction_mismatch_rejects_reference_package(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            root, _, research, encoder, weights, plan = self.fixture(temporary)
            evaluated = research / "main" / "frame" / "seed0" / "stream" / "evaluation"
            record = read_json(evaluated / "evaluation.json")["sequences"][0]
            prediction = evaluated / record["prediction_file"]
            with np.load(prediction, allow_pickle=False) as source:
                arrays = {name: source[name] for name in source.files}
            arrays["probabilities"] = np.roll(arrays["probabilities"], 1, axis=-1)
            np.savez(prediction, **arrays)
            receipts = self.receipts(research, plan)
            self.gate(research, plan, receipts)
            with self.assertRaisesRegex(ValueError, "CPU reference differs"):
                PACKAGER.package_deployment(research, root / "wrong_reference", encoder, weights)
            self.assertFalse((root / "wrong_reference").exists())


if __name__ == "__main__":
    unittest.main()
