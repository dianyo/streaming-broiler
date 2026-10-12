import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from poultry.common import IGNORE, read_json
from poultry.data.audit import audit
from poultry.data.store import load_sequence
from poultry.deployment.streaming import StreamingPredictor
from poultry.evaluation.metrics import TASMetrics, edit_score, segment_counts
from poultry.models.recurrent import delta_scan, mamba_scan
from poultry.models.temporal import build_model
from poultry.preprocessing.prepare import prepare

torch.set_num_threads(1)


class ModelTests(unittest.TestCase):
    def config(self, family):
        return {
            "family": family,
            "hidden_dim": 16,
            "layers": 2,
            "heads": 2,
            "head_dim": 8,
            "state_dim": 4,
            "conv_size": 3,
            "dropout": 0,
            "max_context": 5,
        }

    def test_stream_chunk_and_causality(self):
        for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
            with self.subTest(family=family):
                torch.manual_seed(0)
                model = build_model(self.config(family), 6, 3, 2).eval()
                x = torch.randn(2, 13, 6)
                with torch.no_grad():
                    whole = model(x)
                    state, steps = None, []
                    for i in range(x.shape[1]):
                        result, state = model.step(x[:, i], state)
                        steps.append(result["actions"])
                    torch.testing.assert_close(
                        torch.stack(steps, 1), whole["actions"], atol=2e-5, rtol=2e-5
                    )
                    a, sa = model(x[:, :7], return_state=True)
                    b, _ = model(x[:, 7:], sa, return_state=True)
                    torch.testing.assert_close(
                        torch.cat((a["actions"], b["actions"]), 1),
                        whole["actions"],
                        atol=2e-5,
                        rtol=2e-5,
                    )
                    changed = x.clone()
                    changed[:, 8:] = torch.randn_like(changed[:, 8:]) * 100
                    torch.testing.assert_close(
                        model(changed)["actions"][:, :8],
                        whole["actions"][:, :8],
                        atol=2e-5,
                        rtol=2e-5,
                    )
                model.train()
                output = model(x)["actions"]
                torch.nn.functional.cross_entropy(
                    output.reshape(-1, 3), torch.randint(3, (26,))
                ).backward()
                self.assertTrue(
                    all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                )

    def test_recurrent_state_bounded_and_reset(self):
        for family in ("tcn", "transformer", "mamba2", "gated_delta"):
            model = build_model(self.config(family), 6, 3).eval()
            engine = StreamingPredictor(model, 5)
            x = torch.ones(6)
            for i in range(20):
                engine.update("bird", x, i / 5)
            size = engine.memory_bytes()
            for i in range(20, 40):
                engine.update("bird", x, i / 5)
            self.assertEqual(engine.memory_bytes(), size)
            engine.reset("bird")
            a = engine.update("bird", x, 0)["actions"]
            direct, _ = model.step(x[None])
            torch.testing.assert_close(a, direct["actions"][0])
            with self.assertRaises(ValueError):
                engine.update("bird", x, 0)

    def test_independent_bird_states(self):
        model = build_model(self.config("gated_delta"), 6, 3).eval()
        engine = StreamingPredictor(model, 5)
        x = torch.randn(6)
        a = engine.update("a", x, 0)["actions"]
        for i in range(10):
            engine.update("b", torch.randn(6), i)
        b = engine.update("c", x, 0)["actions"]
        torch.testing.assert_close(a, b)

    def test_exact_window_replay(self):
        model = build_model(self.config("mamba2"), 6, 3).eval()
        engine = StreamingPredictor(model, 5, {"mode": "replay_window", "seconds": 0.6})
        x = torch.randn(7, 6)
        for i in range(7):
            result = engine.update("bird", x[i], i / 5)
            expected = model(x[max(0, i - 2) : i + 1][None])["actions"][0, -1]
            torch.testing.assert_close(result["actions"], expected)

    def test_scan_against_independent_closed_form(self):
        # Scalar constant Mamba-2 recurrence has a geometric-series solution.
        x = torch.ones(1, 4, 1, 1)
        dt = torch.ones(1, 4, 1) * 0.5
        y, state = mamba_scan(
            x,
            dt,
            torch.tensor([-1.0]),
            torch.ones(1, 4, 1),
            torch.ones(1, 4, 1),
            torch.tensor([0.0]),
        )
        decay = np.exp(-0.5)
        expected = [0.5 * (1 - decay**t) / (1 - decay) for t in range(1, 5)]
        np.testing.assert_allclose(y.flatten().numpy(), expected, rtol=1e-6)
        # Unit key, beta=1 replaces (rather than accumulates) the remembered value.
        q = k = torch.ones(1, 3, 1, 1)
        v = torch.tensor([2.0, 5.0, -1.0]).reshape(1, 3, 1, 1)
        y, state = delta_scan(q, k, v, torch.zeros(1, 3, 1), torch.ones(1, 3, 1))
        torch.testing.assert_close(y, v)
        self.assertEqual(state.item(), -1)
        # beta=0: decayed initial memory survives; no write occurs.
        y, _ = delta_scan(
            q,
            k,
            v,
            torch.full((1, 3, 1), np.log(0.5)),
            torch.zeros(1, 3, 1),
            torch.ones(1, 1, 1, 1) * 8,
        )
        torch.testing.assert_close(y.flatten(), torch.tensor([4.0, 2.0, 1.0]))

    def test_every_frame_reset_is_fps_independent(self):
        model = build_model(self.config("mamba2"), 6, 3).eval()
        engine = StreamingPredictor(model, 25, {"mode": "periodic_reset", "steps": 1})
        for i in range(4):
            feature = torch.randn(6)
            output = engine.update("bird", feature, i / 25)
            expected, _ = model.step(feature[None])
            torch.testing.assert_close(output["actions"], expected["actions"][0])


class MetricTests(unittest.TestCase):
    def test_known_scores_and_one_to_one_matching(self):
        t = np.array([0, 0, 1, 1, 2, 2])
        metrics = TASMetrics(3)
        metrics.update(t, t, "perfect")
        result = metrics.compute()
        for name in (
            "macro_f1",
            "accuracy",
            "edit",
            "segment_f1_10",
            "segment_f1_25",
            "segment_f1_50",
        ):
            self.assertEqual(result[name], 100)
        self.assertAlmostEqual(edit_score([0, 1, 0], [0, 1]), 100 / 3 * 2)
        self.assertEqual(segment_counts([0, 0, 1, 0, 0], [0] * 5, 0.1), (1, 2, 0))

    def test_sequence_boundaries_and_ignored_gaps(self):
        metrics = TASMetrics(2)
        metrics.update([0, 1, 0], [0, IGNORE, 0], "a")
        metrics.update([0], [0], "b")
        result = metrics.compute()
        self.assertEqual(result["edit"], 100)
        self.assertEqual(result["segment_f1_50"], 100)
        self.assertEqual(result["per_class_support"], [3, 0])
        self.assertEqual(result["macro_f1"], 50)
        self.assertEqual(result["macro_f1_present"], 100)


class DataTests(unittest.TestCase):
    def test_compound_visibility_and_missing_box_policy(self):
        from poultry.data.labels import LabelPolicy, out_of_sight_ids
        from poultry.preprocessing.prepare import read_annotations

        config = read_json("configs/labels.json")
        policy = LabelPolicy(config)
        self.assertEqual(policy.action("Out_Of_Sight; Eat"), "Eat,Out_of_sight")
        self.assertEqual(out_of_sight_ids({"out_of_sight_ids": [1, 3]}), [1, 3])
        with tempfile.TemporaryDirectory() as temporary:
            raw = self.fixture(temporary)
            path = next((raw / "annotations").glob("*.csv"))
            text = path.read_text().replace("0.1,0.1,0.5,0.5", ",0.1,0.5,0.5", 1)
            path.write_text(text)
            self.assertTrue(np.isnan(read_annotations(path, policy)[1][0][3][0]))

    def fixture(self, directory):
        raw = Path(directory) / "raw"
        (raw / "annotations").mkdir(parents=True)
        stems = [f"{i:03d}_2_29_1920_002_1_05" for i in range(3)]
        for stem in stems:
            with open(raw / "annotations" / f"{stem}.csv", "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "frame",
                        "track",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                        "actions_ground",
                        "postures_ground",
                    ],
                )
                writer.writeheader()
                for frame in list(range(10)) + list(range(12, 22)):
                    writer.writerow(
                        {
                            "frame": frame,
                            "track": 1,
                            "x1": 0.1,
                            "y1": 0.1,
                            "x2": 0.5,
                            "y2": 0.5,
                            "actions_ground": "Eat" if frame % 2 else "Out_Of_Sight",
                            "postures_ground": "Standing",
                        }
                    )
        return raw

    def test_gap_sampling_taxonomy_and_group_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = self.fixture(temporary)
            config = read_json("configs/data.json")
            config.update(native_fps=10, sample_fps=5, min_sequence_seconds=0.5)
            config["split"]["protocol"] = "group"
            root = Path(temporary) / "prepared"
            manifest = prepare(
                raw, root, config, read_json("configs/labels.json"), require_videos=False
            )
            self.assertEqual(len(manifest["sequences"]), 6)
            self.assertEqual(
                set(r["split"] for r in manifest["sequences"]), {"train", "val", "test"}
            )
            for row in manifest["sequences"]:
                arrays = load_sequence(root, row)
                self.assertEqual(len(arrays["labels"]), 5)
                np.testing.assert_allclose(np.diff(arrays["timestamps"]), 0.2)
                self.assertTrue(np.all(np.diff(arrays["frame_indices"]) == 2))
            stats = audit(root, Path(temporary) / "audit")
            self.assertEqual(stats["usable_sequences"], 6)
            self.assertEqual(stats["out_of_sight_fraction"], 1)

    def test_duplicate_rows_rejected(self):
        from poultry.data.labels import LabelPolicy
        from poultry.preprocessing.prepare import read_annotations

        with tempfile.TemporaryDirectory() as temporary:
            raw = self.fixture(temporary)
            path = next((raw / "annotations").glob("*.csv"))
            first = path.read_text().splitlines()[1]
            with path.open("a") as f:
                f.write(first + "\n")
            with self.assertRaises(ValueError):
                read_annotations(path, LabelPolicy(read_json("configs/labels.json")))


if __name__ == "__main__":
    unittest.main()
