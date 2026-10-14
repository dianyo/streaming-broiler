import builtins
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from poultry.common import digest, load_config, read_json
from poultry.data.synthetic import synthetic_cache
from poultry.observability import TrainingObserver
from poultry.training.train import train


class ObservabilityTests(unittest.TestCase):
    def config(self):
        config = load_config("configs/models/frame.json")
        config["model"].update(hidden_dim=8, dropout=0.0)
        config["training"].update(epochs=1, chunk_steps=8, patience=0, warmup_epochs=0)
        return config

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_training_records_failure_and_resumes_from_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, output, config = synthetic_cache(root), root / "run", self.config()
            train(cache, output, config, "cpu")
            config["training"]["epochs"] = 2
            with mock.patch("poultry.training.train.evaluate_model",
                            side_effect=RuntimeError("validation fixture failed")):
                with self.assertRaisesRegex(RuntimeError, "validation fixture failed"):
                    train(cache, output, config, "cpu", output / "last.pt")
            failed = read_json(output / "status.json")
            self.assertEqual(failed["phase"], "failed")
            self.assertTrue(failed["resumed"])
            self.assertEqual(failed["epochs_completed"], 1)
            self.assertEqual(failed["failure"]["type"], "RuntimeError")
            train(cache, output, config, "cpu", output / "last.pt")
            completed = read_json(output / "status.json")
            self.assertEqual(completed["phase"], "completed")
            self.assertEqual(completed["epochs_completed"], 2)
            self.assertGreater(completed["session_chunks_completed"], 0)
            history = read_json(output / "history.json")
            self.assertEqual(completed["chunks_completed"], sum(h["train_chunks"] for h in history))
            for entry in history:
                self.assertGreater(entry["train_seconds"], 0)
                self.assertGreater(entry["validation_seconds"], 0)
                self.assertGreater(entry["train_frames_per_second"], 0)
            events = [json.loads(line)["event"] for line in
                      (output / "events.jsonl").read_text().splitlines()]
            self.assertIn("failed", events)
            self.assertEqual(events[-1], "completed")

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_default_progress_never_imports_tensorboard_and_throttles(self):
        with tempfile.TemporaryDirectory() as temporary:
            original_import = builtins.__import__

            def reject_tensorboard(name, *args, **kwargs):
                if "tensorboard" in name:
                    raise AssertionError("Optional TensorBoard imported without configuration")
                return original_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=reject_tensorboard):
                observer = TrainingObserver(temporary, self.config())
                observer.initialize(self.config(), chunks_completed=0)
                observer.interval = 3600
                observer.progress(phase="training", chunk_index=3)
                self.assertEqual(read_json(Path(temporary) / "status.json")["phase"],
                                 "initializing")
                observer.progress(force=True)
                self.assertEqual(read_json(Path(temporary) / "status.json")["chunk_index"], 3)
                observer.close()

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_requested_missing_tensorboard_has_captured_actionable_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, config = synthetic_cache(root), self.config()
            config["observability"] = {"tensorboard_dir": str(root / "central")}
            original_import = builtins.__import__

            def missing_tensorboard(name, *args, **kwargs):
                if name == "torch.utils.tensorboard":
                    raise ImportError("fixture: not installed")
                return original_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=missing_tensorboard):
                with self.assertRaisesRegex(ImportError, "observability"):
                    train(cache, root / "run", config, "cpu")
            status = read_json(root / "run" / "status.json")
            self.assertEqual(status["phase"], "failed")
            self.assertIn("seed_", status["tensorboard_directory"])
            self.assertIn("uv pip install", status["failure"]["message"])

    @mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
    def test_resume_of_early_stopped_run_does_not_train_an_extra_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, output, config = synthetic_cache(root), root / "run", self.config()
            config["training"].update(epochs=4, patience=1)
            metrics = dict.fromkeys(("macro_f1", "accuracy", "edit", "segment_f1_10",
                                     "segment_f1_25", "segment_f1_50"), 0.0)
            with mock.patch("poultry.training.train.evaluate_model", return_value={"metrics": metrics}):
                train(cache, output, config, "cpu")
            checkpoint_digest = digest(output / "last.pt")
            with mock.patch("poultry.training.train.evaluate_model") as evaluate:
                train(cache, output, config, "cpu", output / "last.pt")
                evaluate.assert_not_called()
            self.assertEqual(digest(output / "last.pt"), checkpoint_digest)
            self.assertEqual(read_json(output / "training_summary.json")["stop_reason"],
                             "early_stopping")


if __name__ == "__main__":
    unittest.main()
