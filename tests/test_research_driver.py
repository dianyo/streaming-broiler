"""Completion receipts must survive interruptions and reject changed research inputs."""
import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from poultry.common import digest, fingerprint, load_config, read_json, write_json
from poultry.data.synthetic import synthetic_cache
from poultry.data.store import verify_feature_contract
from poultry.training.train import train
from poultry.experiments import (
    _artifacts, _digest_input, freeze_research, research_status, run_research, source_contract, verified_tasks,
)


class ResearchDriverTests(unittest.TestCase):
    def minimal_plan(self, root, tasks):
        features = synthetic_cache(root / "fixture")
        project = root / "project"
        project.mkdir()
        output = root / "research"
        output.mkdir()
        contract = {"features": str(features), "manifest_sha256": digest(features / "manifest.json"),
                    "project": str(project), "source": source_contract(project),
                    "python": sys.executable, "config_sha256": {}, "end_to_end_inputs": {},
                    "tasks_hash": fingerprint(tasks)}
        plan = {"contract": contract, "contract_hash": fingerprint(contract), "tasks": tasks,
                "training_tasks": [], "deferred": ["Jetson"], "stretch": []}
        write_json(output / "research_manifest.json", plan)
        write_json(output / "status.json", {"tasks": {}})
        return output, plan

    def task(self, root, name="analysis", dependencies=()):
        destination = root / name
        script = ("from pathlib import Path; import json; "
                  f"p=Path({str(destination)!r}); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'analysis.json').write_text(json.dumps({'complete':True}))")
        return {"id": name, "kind": "analyze", "stage": "analysis", "output": str(destination),
                "command": [sys.executable, "-c", script], "dependencies": list(dependencies), "inputs": []}

    def test_partial_output_is_quarantined_and_success_is_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = self.task(root)
            output, plan = self.minimal_plan(root, [task])
            partial = Path(task["output"])
            partial.mkdir()
            (partial / "partial.json").write_text("unfinished")
            result = run_research(output)
            self.assertEqual(result["verified_complete"], 1)
            self.assertEqual(len(list((output / "quarantine").rglob("partial.json"))), 1)
            self.assertEqual(run_research(output)["executed_now"], 0)
            self.assertEqual(research_status(output)["verified_complete"], 1)
            (partial / "analysis.json").write_text('{"changed":true}')
            self.assertEqual(verified_tasks(plan, output), {})
            self.assertEqual(run_research(output)["executed_now"], 1)

    def test_success_exit_without_artifact_is_failure_with_attempt_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = self.task(root)
            task["command"] = [sys.executable, "-c", "pass"]
            output, _ = self.minimal_plan(root, [task])
            with self.assertRaisesRegex(ValueError, "complete artifact"):
                run_research(output)
            status = read_json(output / "status.json")["tasks"][task["id"]]
            self.assertEqual(status["state"], "failed")
            self.assertTrue(Path(status["attempts"][0]["log"]).is_file())
            self.assertFalse((output / "execution.lock").exists())

    def test_changed_dependency_invalidates_downstream_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.task(root, "first")
            second = self.task(root, "second", ["first"])
            output, plan = self.minimal_plan(root, [first, second])
            run_research(output)
            (Path(first["output"]) / "analysis.json").write_text('{"changed":true}')
            self.assertEqual(verified_tasks(plan, output), {})
            self.assertEqual(run_research(output)["executed_now"], 2)

    def test_changed_command_and_feature_content_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = self.task(root)
            output, plan = self.minimal_plan(root, [task])
            changed = copy.deepcopy(plan)
            changed["tasks"][0]["command"] = [sys.executable, "-c", "pass"]
            write_json(output / "research_manifest.json", changed)
            with self.assertRaisesRegex(ValueError, "altered"):
                run_research(output)
            write_json(output / "research_manifest.json", plan)
            features = Path(plan["contract"]["features"])
            row = read_json(features / "manifest.json")["sequences"][0]
            (features / row["feature_file"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "content changed"):
                run_research(output)

    def test_final_test_cannot_run_before_explicit_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = self.task(root)
            task["split"] = "test"
            output, _ = self.minimal_plan(root, [task])
            with self.assertRaisesRegex(RuntimeError, "--final-test"):
                run_research(output)
            self.assertFalse(Path(task["output"]).exists())
            self.assertEqual(run_research(output, final_test=True)["verified_complete"], 1)
            self.assertTrue((output / "final_test_gate.json").is_file())

    def test_interrupted_training_resumes_last_checkpoint_in_place(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = load_config("configs/models/frame.json")
            config["model"].update(hidden_dim=16)
            config["training"].update(epochs=2, patience=0, amp=False, chunk_steps=16,
                                      warmup_epochs=0)
            config_path = root / "config.json"
            write_json(config_path, config)
            destination = root / "fit"
            task = {"id": "train", "kind": "train", "stage": "train", "output": str(destination),
                    "command": [sys.executable, "-m", "poultry", "train", "--features",
                                str(root / "fixture" / "features"), "--config", str(config_path),
                                "--output", str(destination), "--device", "cpu"],
                    "dependencies": [], "inputs": [str(config_path)], "config": config}
            output, plan = self.minimal_plan(root, [task])
            features = Path(plan["contract"]["features"])
            manifest = read_json(features / "manifest.json")
            task["feature_contract_hash"] = verify_feature_contract(features, manifest)
            task["split_hash"] = fingerprint(manifest["split_definition"])
            plan["contract"]["tasks_hash"] = fingerprint([task])
            plan["contract_hash"] = fingerprint(plan["contract"])
            write_json(output / "research_manifest.json", plan)
            first_epoch = copy.deepcopy(config)
            first_epoch["training"]["epochs"] = 1
            train(features, destination, first_epoch, "cpu")
            self.assertEqual(run_research(output)["verified_complete"], 1)
            attempt = read_json(output / "status.json")["tasks"]["train"]["attempts"][0]
            self.assertIn("--resume", attempt["command"])
            self.assertEqual(read_json(destination / "training_summary.json")["epochs_completed"], 2)
            self.assertFalse((output / "quarantine").exists())
            self.assertEqual(run_research(output)["executed_now"], 0)

    def test_first_epoch_last_only_recovers_and_score_corruption_is_rejected(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = load_config("configs/models/frame.json")
            config["model"].update(hidden_dim=16)
            config["training"].update(epochs=2, patience=0, amp=False, chunk_steps=16,
                                      warmup_epochs=0)
            config_path, destination = root / "config.json", root / "fit"
            write_json(config_path, config)
            task = {"id": "train", "kind": "train", "stage": "train", "output": str(destination),
                    "command": [sys.executable, "-m", "poultry", "train", "--features",
                                str(root / "fixture" / "features"), "--config", str(config_path),
                                "--output", str(destination), "--device", "cpu"],
                    "dependencies": [], "inputs": [str(config_path)], "config": config}
            output, plan = self.minimal_plan(root, [task])
            features = Path(plan["contract"]["features"])
            manifest = read_json(features / "manifest.json")
            task["feature_contract_hash"] = verify_feature_contract(features, manifest)
            task["split_hash"] = fingerprint(manifest["split_definition"])
            plan["contract"]["tasks_hash"] = fingerprint([task])
            plan["contract_hash"] = fingerprint(plan["contract"])
            write_json(output / "research_manifest.json", plan)
            first_epoch = copy.deepcopy(config)
            first_epoch["training"]["epochs"] = 1
            train(features, destination, first_epoch, "cpu")
            last = torch.load(destination / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(last["stale_epochs"], 0)
            # Preserve real first-epoch weights/history while representing interruption
            # before epoch two of the already-frozen two-epoch budget.
            last["config"] = config
            torch.save(last, destination / "last.pt")
            (destination / "best.pt").unlink()
            (destination / "best_validation.json").unlink()
            self.assertEqual(run_research(output)["verified_complete"], 1)
            attempt = read_json(output / "status.json")["tasks"]["train"]["attempts"][0]
            self.assertIn("--resume", attempt["command"])
            self.assertFalse((output / "quarantine").exists())
            self.assertEqual(read_json(destination / "training_summary.json")["epochs_completed"], 2)
            best = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
            best["best_score"] -= 1
            torch.save(best, destination / "best.pt")
            with self.assertRaisesRegex(ValueError, "selection score"):
                _artifacts(task)
            self.assertEqual(verified_tasks(plan, output), {})

    def test_existing_final_gate_rejects_contract_or_training_receipt_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            training = self.task(root, "training")
            final = self.task(root, "final", ["training"])
            final["split"] = "test"
            output, plan = self.minimal_plan(root, [training, final])
            plan["training_tasks"] = [training["id"]]
            write_json(output / "research_manifest.json", plan)
            run_research(output, final_test=True)
            gate_path = output / "final_test_gate.json"
            gate = read_json(gate_path)
            for key, value in (("contract_hash", "stale"), ("training_receipt_hashes", {"training": "stale"})):
                changed = {**gate, key: value}
                write_json(gate_path, changed)
                before = gate_path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "Existing final_test_gate"):
                    run_research(output, final_test=True)
                self.assertEqual(gate_path.read_bytes(), before)
                self.assertFalse((output / "execution.lock").exists())
            write_json(gate_path, gate)
            artifact = Path(training["output"]) / "analysis.json"
            artifact.write_text('{"changed":true}')
            with self.assertRaisesRegex(RuntimeError, "current verified training receipts"):
                run_research(output, final_test=True)
            self.assertEqual(read_json(gate_path), gate)
            self.assertFalse((output / "quarantine").exists())

    def test_training_workers_overlap_but_profile_runs_quiescent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            alive = root / "alive"
            alive.mkdir()
            starts = root / "starts"
            starts.mkdir()
            tasks = []
            for name, delay in (("a", .15), ("b", .05), ("c", .01)):
                task = self.task(root, name)
                task["kind"] = "train"
                script = f"""from pathlib import Path
import time
alive = Path({str(alive)!r})
starts = Path({str(starts)!r})
marker = alive / {name!r}
marker.touch()
(starts / {name!r}).touch()
assert len(list(alive.iterdir())) <= 2
if {name!r} in ('a', 'b'):
    deadline = time.monotonic() + 5
    while not ((starts / 'a').exists() and (starts / 'b').exists()):
        assert time.monotonic() < deadline, 'training did not overlap'
        time.sleep(.01)
time.sleep({delay})
marker.unlink()
p = Path({task['output']!r})
p.mkdir()
(p / 'analysis.json').write_text('{{"complete":true}}')
"""
                task["command"] = [sys.executable, "-c", script]
                tasks.append(task)
            profile = self.task(root, "profile")
            profile["stage"] = "systems"
            profile["command"][-1] = (f"from pathlib import Path; assert not list(Path({str(alive)!r}).iterdir()); " +
                                      profile["command"][-1])
            tasks.append(profile)
            output, plan = self.minimal_plan(root, tasks)

            def fake_training_artifacts(task):
                if task["kind"] == "train":
                    path = Path(task["output"]) / "analysis.json"
                    return {str(path): digest(path)}
                return _artifacts(task)

            with patch("poultry.experiments._artifacts", side_effect=fake_training_artifacts):
                result = run_research(output, workers=2)
                self.assertEqual(result["executed_now"], 4)
                self.assertEqual(len(verified_tasks(plan, output)), 4)
            status = read_json(output / "status.json")
            self.assertEqual(status["training_workers"], 2)
            self.assertTrue(all(status["tasks"][name]["state"] == "complete" for name in ('a', 'b', 'c', 'profile')))

    def test_worker_failure_interrupts_other_owned_training_processes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            failure, running = self.task(root, "failure"), self.task(root, "running")
            for task in (failure, running):
                task["kind"] = "train"
            failure["command"] = [sys.executable, "-c", "import time; time.sleep(.1); raise SystemExit(7)"]
            running["command"] = [sys.executable, "-c", "import time; time.sleep(30)"]
            output, _ = self.minimal_plan(root, [failure, running])
            with self.assertRaises(subprocess.CalledProcessError):
                run_research(output, workers=2)
            status = read_json(output / "status.json")["tasks"]
            self.assertEqual(status["failure"]["state"], "failed")
            self.assertEqual(status["running"]["state"], "failed")
            self.assertIn("Scheduler interrupted", status["running"]["attempts"][0]["error"])
            self.assertFalse((output / "execution.lock").exists())

    def test_weight_directory_fingerprint_ignores_cache_and_detects_weight_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config.json").write_text('{"model":"fixture"}')
            weights = root / "model.safetensors"
            weights.write_bytes(b"weights")
            before = _digest_input(root)
            (root / ".cache").mkdir()
            (root / ".cache" / "download.lock").write_text("transient")
            self.assertEqual(_digest_input(root), before)
            weights.write_bytes(b"changed weights")
            self.assertNotEqual(_digest_input(root), before)

    def test_core_plan_keeps_all_models_seeds_and_protocols(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = synthetic_cache(root / "fixture")
            spec = load_config("configs/experiments/research_core.json")
            spec["end_to_end"] = False
            spec_path = root / "spec.json"
            write_json(spec_path, spec)

            def match_stub(features, output, target):
                for name in ("tcn", "transformer", "mamba2", "gated_delta"):
                    write_json(Path(output) / f"{name}.json", load_config(f"configs/models/{name}.json"))
                write_json(Path(output) / "capacity_match.json", {"fixture": True})

            with patch("poultry.models.capacity.match_capacity", side_effect=match_stub):
                plan = freeze_research(spec_path, features, root / "research", project=Path.cwd())
            self.assertEqual(len(plan["training_tasks"]), 69)
            trains = [t for t in plan["tasks"] if t["kind"] == "train"]
            self.assertTrue(all(t["config"]["observability"]["run_name"] ==
                                t["id"].removesuffix("/train") for t in trains))
            self.assertTrue(all(t["config"]["training"]["epochs"] == 50 for t in trains))
            self.assertTrue(all(t["config"]["training"]["patience"] == 10 for t in trains))
            exact = [t for t in plan["tasks"] if t["stage"] == "context_test" and t["kind"] == "evaluate"]
            self.assertEqual(len(exact), 60)
            self.assertTrue(all(t["split"] == "test" and t["expected_sequences"] == 1 for t in exact))
            benches = [t for t in plan["tasks"] if t["kind"] == "benchmark"]
            self.assertTrue(all("--features" in t["command"] for t in benches))
            replay_benches = [t for t in benches if t["id"].startswith("context/")
                              and "/exact_" in t["id"] and ("/mamba2/" in t["id"] or "/gated_delta/" in t["id"])]
            self.assertEqual(len(replay_benches), 24)
            for bench in replay_benches:
                command = bench["command"]
                expected = "mamba_ssm" if "/mamba2/" in bench["id"] else "fla"
                self.assertEqual(command[command.index("--backend") + 1], expected)
            self.assertTrue(all("--backend" not in t["command"] for t in benches if t not in replay_benches))
            full_history_attention = [t for t in benches if
                t["id"].startswith("context/transformer/") and "/full_history/" in t["id"]]
            self.assertEqual(len(full_history_attention), 3)
            self.assertTrue(all(t["lengths"] == [100, 1000, 10000] for t in full_history_attention))
            finite_or_recurrent_context = [t for t in benches if
                t["id"].startswith("context/") and t not in full_history_attention]
            self.assertTrue(all(t["lengths"] == [1000] for t in finite_or_recurrent_context))
            training_by_id = {t["id"]: t for t in trains}
            for evaluated in (t for t in plan["tasks"] if t["kind"] == "evaluate"):
                source = training_by_id[evaluated["dependencies"][0]]["config"]["model"]
                if source["family"] in {"mamba2", "gated_delta"}:
                    command = evaluated["command"]
                    self.assertEqual(command[command.index("--backend") + 1], source["backend"])
                    self.assertIn(source["backend"], {"mamba_ssm", "fla"})
            self.assertTrue(all("--chunk-size" in t["command"] for t in exact))
            resets = [t for t in plan["tasks"] if t["kind"] == "evaluate" and
                      t["stage"] == "reset_test" and "/normal/" not in t["id"]]
            self.assertTrue(all("--chunk-size" in t["command"] for t in resets))
            oracle = [t for t in plan["tasks"] if t["kind"] == "evaluate" and "oracle_reset_8s" in t["id"]]
            caches = [t for t in plan["tasks"] if t["kind"] == "evaluate" and t["stage"] == "cache_windows_test"]
            self.assertTrue(all("--chunk-size" in t["command"] for t in oracle + caches))


if __name__ == "__main__":
    unittest.main()
