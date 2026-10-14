"""Parallel extraction preserves full preparation metadata and trusts only verified videos."""
import copy
import importlib.util
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np

from poultry.common import digest, fingerprint, read_json, write_json
from poultry.data.store import feature_content_hash, load_sequence, preparation_hash, verify_feature_contract
from poultry.data.synthetic import synthetic_cache

spec = importlib.util.spec_from_file_location("extract_parallel", "scripts/extract_parallel.py")
parallel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parallel)


class ParallelExtractionTests(unittest.TestCase):
    def fixture(self, root):
        prepared = synthetic_cache(root / "fixture")
        original = read_json(prepared / "manifest.json")
        feature_rows = copy.deepcopy(original["sequences"])
        for index, row in enumerate(feature_rows):
            arrays = load_sequence(prepared, row, features=True)
            if index == 0:
                arrays["crop_valid"][0] = False
                np.savez_compressed(prepared / row["sequence_file"],
                                    **{k: v for k, v in arrays.items() if k != "features"})
                row["sequence_sha256"] = digest(prepared / row["sequence_file"])
                original["sequences"][index]["sequence_sha256"] = row["sequence_sha256"]
            values = np.array(arrays["features"], copy=True)
            values[~arrays["crop_valid"].astype(bool)] = 0
            np.save(prepared / row["feature_file"], values)
            row["feature_sha256"] = digest(prepared / row["feature_file"])
        source = copy.deepcopy(original)
        source.pop("feature_contract")
        for row in source["sequences"]:
            row.pop("feature_file")
            row.pop("feature_sha256")
        write_json(prepared / "manifest.json", source)
        weights = root / "weights"
        weights.mkdir()
        (weights / "model.safetensors").write_bytes(b"synthetic fixture only")
        encoder = {"model": "SYNTHETIC_CPU_FIXTURE", "backend": "huggingface", "feature_dim": 8,
                   "compute_dtype": "bfloat16", "input_size": 224,
                   "mean": [.485, .456, .406], "std": [.229, .224, .225]}
        encoder_path = root / "encoder.json"
        write_json(encoder_path, encoder)
        output = root / "parallel"
        raw_root = root / "actual_raw_root"
        raw_root.mkdir()
        plan = parallel.initialize(prepared, output, encoder_path, weights, raw_root)
        return prepared, feature_rows, source, output, plan

    def serial_source(self, root, prepared, feature_rows, plan, complete_count=None):
        serial = root / "serial"
        serial.mkdir()
        for name in ("label_schema.json", "filtering_report.json"):
            parallel.link_or_copy(prepared / name, serial / name)
        by_stem = {}
        for row in feature_rows:
            for key in ("sequence_file", "feature_file"):
                parallel.link_or_copy(prepared / row[key], serial / row[key])
            by_stem.setdefault(row["video_stem"], []).append(row)
        if complete_count is not None:
            by_stem = dict(list(by_stem.items())[:complete_count])
        write_json(serial / "extraction_state.json", {
            "identity": plan["contract"]["identity"], "status": "running",
            "completed_videos": by_stem})
        return serial

    def test_adopt_and_merge_preserves_frozen_full_schema_split_and_alignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, rows, source, output, plan = self.fixture(root)
            serial = self.serial_source(root, prepared, rows, plan)
            adopted = parallel.adopt_serial_completed(plan, serial)
            self.assertEqual(len(adopted), 3)
            self.assertEqual(parallel.adopt_serial_completed(plan, serial), [])
            merged = parallel.merge_parts(plan, output)
            self.assertEqual(merged["raw_root"], plan["contract"]["raw_root"])
            self.assertEqual(merged["split_definition"], source["split_definition"])
            self.assertEqual(merged["source_fingerprint"], source["source_fingerprint"])
            self.assertEqual(merged["data_config"], source["data_config"])
            self.assertEqual(merged["native_fps"], source["native_fps"])
            self.assertEqual(merged["sample_fps"], source["sample_fps"])
            self.assertEqual(digest(output / "label_schema.json"), digest(prepared / "label_schema.json"))
            self.assertEqual(merged["feature_contract"]["preparation_hash"], preparation_hash(source))
            self.assertEqual(merged["feature_contract"]["feature_content_hash"], feature_content_hash(merged))
            self.assertEqual(verify_feature_contract(output, merged), fingerprint(merged["feature_contract"]))
            self.assertEqual([r["sequence_id"] for r in merged["sequences"]],
                             [r["sequence_id"] for r in source["sequences"]])
            for expected, actual in zip(rows, merged["sequences"], strict=True):
                before, after = load_sequence(prepared, expected, True), load_sequence(output, actual, True)
                for name in ("features", "labels", "frame_indices", "timestamps", "crop_valid"):
                    np.testing.assert_array_equal(before[name], after[name])
            # All seeded parts remain valid, immutable complete caches after the global merge.
            for video in plan["videos"]:
                parallel.validate_part(plan, video, require_receipt=True)

    def test_serial_adoption_checks_identity_and_ignores_uncommitted_partial_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, rows, _, _, plan = self.fixture(root)
            serial = self.serial_source(root, prepared, rows, plan, complete_count=1)
            self.assertEqual(len(parallel.adopt_serial_completed(plan, serial)), 1)
            self.assertEqual(sum((Path(v["output"]) / "complete_receipt.json").exists()
                                 for v in plan["videos"]), 1)
            state = read_json(serial / "extraction_state.json")
            state["identity"] = "different batch/encoder"
            write_json(serial / "extraction_state.json", state)
            with self.assertRaisesRegex(ValueError, "same full extraction identity"):
                parallel.adopt_serial_completed(plan, serial)

    def test_corrupt_feature_and_changed_source_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, rows, _, _, plan = self.fixture(root)
            serial = self.serial_source(root, prepared, rows, plan)
            state = read_json(serial / "extraction_state.json")
            stem = next(iter(state["completed_videos"]))
            state["completed_videos"][stem][0]["split"] = "not-the-source-split"
            write_json(serial / "extraction_state.json", state)
            with self.assertRaisesRegex(ValueError, "source annotation metadata"):
                parallel.adopt_serial_completed(plan, serial)
            state["completed_videos"][stem][0]["split"] = rows[0]["split"]
            write_json(serial / "extraction_state.json", state)
            (serial / rows[0]["feature_file"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Corrupt part feature"):
                parallel.adopt_serial_completed(plan, serial)

    def test_missing_duplicate_and_mismatched_encoder_parts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, rows, _, output, plan = self.fixture(root)
            serial = self.serial_source(root, prepared, rows, plan)
            parallel.adopt_serial_completed(plan, serial)
            video = plan["videos"][0]
            part_path = Path(video["output"]) / "manifest.json"
            part = read_json(part_path)
            part["feature_contract"]["encoder"]["compute_dtype"] = "float32"
            write_json(part_path, part)
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                parallel.merge_parts(plan, output)
            part["feature_contract"]["encoder"]["compute_dtype"] = "bfloat16"
            part["sequences"].append(part["sequences"][0])
            write_json(part_path, part)
            with self.assertRaisesRegex(ValueError, "Duplicate sequence"):
                parallel.merge_parts(plan, output)
            part["sequences"].pop()
            write_json(part_path, part)
            duplicate_plan = copy.deepcopy(plan)
            duplicate_plan["videos"].append(video)
            with self.assertRaisesRegex(ValueError, "Duplicate sequence across"):
                parallel.merge_parts(duplicate_plan, output)
            (Path(plan["videos"][-1]["output"]) / "complete_receipt.json").unlink()
            with self.assertRaises(FileNotFoundError):
                parallel.merge_parts(plan, output)

    def test_checksum_valid_nonzero_missing_crop_feature_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, rows, _, _, plan = self.fixture(root)
            serial = self.serial_source(root, prepared, rows, plan)
            feature_path = serial / rows[0]["feature_file"]
            values = np.load(feature_path)
            values[0] = 7
            np.save(feature_path, values)
            state = read_json(serial / "extraction_state.json")
            state["completed_videos"][rows[0]["video_stem"]][0]["feature_sha256"] = digest(feature_path)
            write_json(serial / "extraction_state.json", state)
            with self.assertRaisesRegex(ValueError, "zero vector"):
                parallel.adopt_serial_completed(plan, serial)

    def test_scheduler_isolates_worker_commands_events_and_aggregates_verified_progress(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared, rows, _, output, plan = self.fixture(root)
            serial = self.serial_source(root, prepared, rows, plan)
            calls, event_dirs, scalars = [], [], []
            central = root / "tensorboard"

            class Writer:
                def __init__(self, directory, **kwargs):
                    event_dirs.append(directory)
                def add_scalar(self, tag, value, step):
                    scalars.append((tag, value, step))
                def flush(self):
                    pass
                def close(self):
                    pass

            def worker(command, **kwargs):
                calls.append((command, kwargs["env"]))
                prepared_path = command[command.index("--data") + 1]
                video = next(v for v in plan["videos"] if v["prepared"] == prepared_path)
                seed = root / "seed" / video["stem"]
                seed.mkdir(parents=True)
                serial_state = read_json(serial / "extraction_state.json")
                serial_state["completed_videos"] = {
                    video["stem"]: serial_state["completed_videos"][video["stem"]]}
                write_json(seed / "extraction_state.json", serial_state)
                for name in ("label_schema.json", "filtering_report.json"):
                    parallel.link_or_copy(serial / name, seed / name)
                for row in serial_state["completed_videos"][video["stem"]]:
                    for name in ("sequence_file", "feature_file"):
                        parallel.link_or_copy(serial / row[name], seed / row[name])
                restricted = copy.deepcopy(plan)
                restricted["videos"] = [video]
                parallel.adopt_serial_completed(restricted, seed)
                return SimpleNamespace(poll=lambda: 0, wait=lambda **kwargs: 0)

            with patch.object(parallel, "provenance", return_value={"fixture": True}), \
                    patch.object(parallel.subprocess, "Popen", side_effect=worker), patch.dict(
                sys.modules, {"torch.utils.tensorboard": SimpleNamespace(SummaryWriter=Writer)}
            ):
                result = parallel.run(plan, output, workers=2, tensorboard_dir=central)
            self.assertEqual(result["videos"], 3)
            self.assertEqual(len(calls), 3)
            outputs, inputs, worker_events = set(), set(), set()
            for command, env in calls:
                self.assertEqual(command[command.index("--batch-size") + 1], "192")
                self.assertEqual(command[command.index("--encoder") + 1], plan["encoder_path"])
                self.assertEqual(command[command.index("--raw-root") + 1], plan["contract"]["raw_root"])
                outputs.add(command[command.index("--output") + 1])
                inputs.add(command[command.index("--data") + 1])
                worker_events.add(env["POULTRY_TENSORBOARD_DIR"])
            self.assertEqual(len(outputs), 3)
            self.assertEqual(len(inputs), 3)
            self.assertEqual(len(worker_events), 3)
            self.assertEqual(event_dirs, [str(central / "_feature_extraction_parallel")])
            self.assertTrue(scalars)
            progress = read_json(output / "global_progress.json")
            self.assertEqual(progress["phase"], "completed")
            self.assertEqual(progress["verified_observations"], plan["total_observations"])
            self.assertEqual(progress["videos_active"], 0)
            self.assertEqual(progress["completed_videos"], 3)

    def test_weight_fingerprint_matches_encoder_algorithm_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, _, _, plan = self.fixture(root)
            weights = Path(plan["contract"]["weights"])
            expected = fingerprint({"model.safetensors": digest(weights / "model.safetensors")})
            self.assertEqual(parallel.weight_fingerprint(weights), expected)
            (weights / ".cache").mkdir()
            (weights / ".cache" / "download.lock").write_text("not a weight")
            parallel.validate_plan(plan)
            (weights / "model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "weights changed"):
                parallel.validate_plan(plan)


if __name__ == "__main__":
    unittest.main()
