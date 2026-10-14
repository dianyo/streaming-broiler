import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from poultry.common import load_config, read_json, write_json
from poultry.data.synthetic import synthetic_cache
from poultry.training.train import train


METRICS = ("macro_f1", "accuracy", "edit", "segment_f1_10", "segment_f1_25", "segment_f1_50")


def validation(score):
    return {"metrics": dict.fromkeys(METRICS, float(score))}


@mock.patch.dict(os.environ, {"POULTRY_TENSORBOARD_DIR": ""})
class CheckpointRecoveryTests(unittest.TestCase):
    def config(self, epochs):
        config = load_config("configs/models/frame.json")
        config["model"].update(hidden_dim=8, dropout=0.1)
        config["training"].update(epochs=epochs, chunk_steps=8, patience=0, warmup_epochs=0)
        return config

    def assert_tree_equal(self, left, right):
        self.assertIs(type(left), type(right))
        if torch.is_tensor(left):
            self.assertEqual(left.dtype, right.dtype)
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        elif isinstance(left, dict):
            self.assertEqual(list(left), list(right))
            for key in left:
                self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right, strict=True):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(left, right)

    def fit(self, cache, output, config, scores, resume=None):
        with mock.patch("poultry.training.train.evaluate_model",
                        side_effect=[validation(score) for score in scores]):
            return train(cache, output, config, "cpu", resume)

    def interrupt_best_write(self, cache, output, config, score, resume=None):
        original_save = torch.save

        def fail_best(value, destination, *args, **kwargs):
            if Path(destination).name == "best.tmp":
                raise RuntimeError("fixture interrupted best write")
            return original_save(value, destination, *args, **kwargs)

        with mock.patch("poultry.training.train.torch.save", side_effect=fail_best):
            with self.assertRaisesRegex(RuntimeError, "interrupted best write"):
                self.fit(cache, output, config, [score], resume)

    def test_first_epoch_last_only_recovers_and_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, output, config = synthetic_cache(root), root / "resumed", self.config(1)
            self.interrupt_best_write(cache, output, config, 1)
            self.assertTrue((output / "last.pt").is_file())
            self.assertFalse((output / "best.pt").exists())
            write_json(output / "history.json", [{"stale_fixture": True}])
            with mock.patch("poultry.training.train.evaluate_model") as evaluate:
                train(cache, output, config, "cpu", output / "last.pt")
                evaluate.assert_not_called()
            last = torch.load(output / "last.pt", weights_only=True)
            best = torch.load(output / "best.pt", weights_only=True)
            self.assert_tree_equal(last, best)
            self.assertEqual(read_json(output / "history.json"), last["history"])
            recovered = read_json(output / "best_validation.json")
            self.assertEqual(recovered["metrics"], last["history"][-1]["validation"])
            self.assertEqual(recovered["detail_scope"], "checkpoint_history_metrics_only")
            self.assertEqual(recovered["selected_epoch"], 0)
            self.assertTrue(recovered["recovered_from_checkpoint"])
            self.assertNotIn("per_class_f1", recovered["metrics"])
            config["training"]["epochs"] = 3
            self.fit(cache, output, config, [2, 2], output / "last.pt")
            self.fit(cache, root / "continuous", config, [1, 2, 2])
            resumed = torch.load(output / "last.pt", weights_only=True)
            continuous = torch.load(root / "continuous" / "last.pt", weights_only=True)
            for key in ("model_state", "optimizer_state", "epoch", "best_score", "stale_epochs"):
                self.assert_tree_equal(resumed[key], continuous[key])

    def test_older_best_recovers_new_selected_weights_and_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, output, config = synthetic_cache(root), root / "resumed", self.config(1)
            self.fit(cache, output, config, [1])
            config["training"]["epochs"] = 2
            self.interrupt_best_write(cache, output, config, 2, output / "last.pt")
            self.assertEqual(torch.load(output / "best.pt", weights_only=True)["epoch"], 0)
            self.assertEqual(len(read_json(output / "history.json")), 1)
            self.fit(cache, output, config, [], output / "last.pt")
            saved = torch.load(output / "last.pt", weights_only=True)
            self.assert_tree_equal(saved, torch.load(output / "best.pt", weights_only=True))
            self.assertEqual(read_json(output / "history.json"), saved["history"])
            self.assertEqual(read_json(output / "best_validation.json")["selected_epoch"], 1)
            config["training"]["epochs"] = 4
            self.fit(cache, output, config, [2, 3], output / "last.pt")
            self.fit(cache, root / "continuous", config, [1, 2, 2, 3])
            resumed = torch.load(output / "last.pt", weights_only=True)
            continuous = torch.load(root / "continuous" / "last.pt", weights_only=True)
            self.assert_tree_equal(resumed["model_state"], continuous["model_state"])
            self.assert_tree_equal(resumed["optimizer_state"], continuous["optimizer_state"])

    def test_missing_or_lagging_best_after_stale_epoch_is_unrecoverable(self):
        for missing in (True, False):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                cache, output, config = synthetic_cache(root), root / "run", self.config(2)
                self.fit(cache, output, config, [2, 1])
                if missing:
                    (output / "best.pt").unlink()
                else:
                    best = torch.load(output / "best.pt", weights_only=True)
                    best["best_score"] = 0.0
                    best["history"][0]["validation"]["macro_f1"] = 0.0
                    torch.save(best, output / "best.pt")
                with mock.patch("poultry.training.train.evaluate_model") as evaluate:
                    with self.assertRaisesRegex(ValueError, "Unrecoverable best checkpoint"):
                        train(cache, output, config, "cpu", output / "last.pt")
                    evaluate.assert_not_called()

    def test_interruption_after_best_write_recovers_validation_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, output, config = synthetic_cache(root), root / "run", self.config(1)
            self.fit(cache, output, config, [1])
            config["training"]["epochs"] = 2

            def fail_validation(path, value):
                if Path(path).name == "best_validation.json" and value["selected_epoch"] == 1:
                    raise RuntimeError("fixture interrupted validation report")
                return write_json(path, value)

            with mock.patch("poultry.training.train.write_json", side_effect=fail_validation):
                with self.assertRaisesRegex(RuntimeError, "interrupted validation report"):
                    self.fit(cache, output, config, [2], output / "last.pt")
            self.assertEqual(read_json(output / "best_validation.json")["selected_epoch"], 0)
            self.fit(cache, output, config, [], output / "last.pt")
            recovered = read_json(output / "best_validation.json")
            self.assertEqual(recovered["selected_epoch"], 1)
            self.assertEqual(recovered["recovered_from"], "best.pt")
            self.assertEqual(recovered["detail_scope"], "checkpoint_history_metrics_only")
            self.assertEqual(recovered["metrics"]["macro_f1"], 2)

    def test_changed_settings_and_bad_headers_reject_before_recovery(self):
        for change in ("removed_setting", "changed_setting", "schema", "score_history"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                cache, output, config = synthetic_cache(root), root / "run", self.config(1)
                self.interrupt_best_write(cache, output, config, 1)
                updated = copy.deepcopy(config)
                if change == "removed_setting":
                    updated["training"].pop("warmup_epochs")
                elif change == "changed_setting":
                    updated["training"]["learning_rate"] *= 2
                else:
                    saved = torch.load(output / "last.pt", weights_only=True)
                    if change == "schema":
                        saved["label_schema"]["actions"].reverse()
                    else:
                        saved["best_score"] += 1
                    torch.save(saved, output / "last.pt")
                with self.assertRaises(ValueError):
                    train(cache, output, updated, "cpu", output / "last.pt")
                self.assertFalse((output / "best.pt").exists())


if __name__ == "__main__":
    unittest.main()
