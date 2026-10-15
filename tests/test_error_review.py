"""Error review must show actual frames and retain all models, masks and frozen labels."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from poultry.common import IGNORE, digest, fingerprint, read_json, write_json
from poultry.data.store import feature_content_hash, load_sequence, preparation_hash, verify_feature_contract
from poultry.data.synthetic import synthetic_cache

spec = importlib.util.spec_from_file_location("review_error_cases", "scripts/review_error_cases.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class ErrorReviewTests(unittest.TestCase):
    def fixture(self, root, errors=True, frame_base=0):
        features = synthetic_cache(root / "fixture")
        manifest = read_json(features / "manifest.json")
        schema = read_json(features / "label_schema.json")
        if frame_base:
            manifest["data_config"]["frame_index_base"] = frame_base
            for row in manifest["sequences"]:
                original = load_sequence(features, row)
                original["frame_indices"] += frame_base
                np.savez_compressed(features / row["sequence_file"], **original)
                row["sequence_sha256"] = digest(features / row["sequence_file"])
                row["native_start_frame"] += frame_base
                row["native_end_frame"] += frame_base
        test_row = next(r for r in manifest["sequences"] if r["split"] == "test")
        arrays = load_sequence(features, test_row, features=True)
        arrays["labels"][0] = IGNORE
        arrays["crop_valid"][0] = False
        arrays["bboxes"][0] = np.nan
        values = np.array(arrays.pop("features"), copy=True)
        values[0] = 0
        np.save(features / test_row["feature_file"], values)
        np.savez_compressed(features / test_row["sequence_file"], **arrays)
        test_row["sequence_sha256"] = digest(features / test_row["sequence_file"])
        test_row["feature_sha256"] = digest(features / test_row["feature_file"])
        manifest["feature_contract"]["preparation_hash"] = preparation_hash(manifest)
        manifest["feature_contract"]["feature_content_hash"] = feature_content_hash(manifest)
        write_json(features / "manifest.json", manifest)
        counts = np.zeros(len(schema["actions"]), dtype=int)
        for row in manifest["sequences"]:
            if row["split"] == "train":
                y = load_sequence(features, row)["labels"]
                counts += np.bincount(y[y != IGNORE], minlength=len(counts))
        run = root / "runs"
        test_rows = [r for r in manifest["sequences"] if r["split"] == "test"]
        for model_index, family in enumerate(review.FAMILIES):
            evaluated = run / "main" / family / "seed0" / "stream" / "evaluation"
            prediction_rows = []
            for row in test_rows:
                original = load_sequence(features, row)
                p = original["labels"].copy()
                p[p == IGNORE] = 0
                if errors:
                    p[1:5] = (p[1:5] + 1) % len(counts)
                    p[17:20] = (p[17:20] + 1) % len(counts)
                    p[24:28] = (p[24:28] + model_index % 2 + 1) % len(counts)
                probability = np.eye(len(counts), dtype=np.float32)[p]
                relative = f"predictions/{row['sequence_id']}.npz"
                path = evaluated / relative
                path.parent.mkdir(parents=True)
                np.savez_compressed(path, predicted=p, probabilities=probability,
                    labels=original["labels"], frame_indices=original["frame_indices"],
                    timestamps=original["timestamps"], crop_valid=original["crop_valid"])
                prediction_rows.append({**row, "prediction_file": relative})
            write_json(evaluated / "evaluation.json", {
                "split": "test", "feature_contract_hash": verify_feature_contract(features, manifest),
                "split_hash": fingerprint(manifest["split_definition"]), "label_schema": schema,
                "training_config": {"seed": 0}, "model": {"family": family}, "protocol": {"mode": "stream"},
                "training_frame_counts": counts.tolist(), "sequences": prediction_rows})
            checkpoint = run / "main" / family / "seed0" / "fit" / "best.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"Synthetic fixture checkpoint placeholder; no research evidence")
        raw = root / "raw"
        for row in test_rows:
            path = raw / row["video_file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), manifest["native_fps"], (320, 240))
            self.assertTrue(writer.isOpened())
            for frame in range(40):
                image = np.full((240, 320, 3), (frame * 5 % 256, 100, 180), dtype=np.uint8)
                cv2.rectangle(image, (40, 40), (180, 150), (20, frame * 5 % 256, 220), -1)
                cv2.putText(image, str(frame), (15, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                writer.write(image)
            writer.release()
        return run, features, raw, manifest, schema

    def test_actual_video_images_timelines_and_all_model_alignment_are_checksummed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, features, raw, manifest, schema = self.fixture(root)
            output = root / "review"
            result = review.review(run, features, raw, output, per_category=1)
            self.assertTrue(result["cases"])
            self.assertEqual(result["feature_contract_hash"], verify_feature_contract(features, manifest))
            self.assertEqual(result["family_order"], list(review.FAMILIES))
            self.assertTrue(result["does_not_select_models_or_tune_protocol"])
            self.assertEqual(result["manual_review_status"], "pending")
            self.assertEqual(result["categories"]["long_behavior"]["status"], "no_case")
            self.assertEqual(result["categories"]["inactive_resting"]["status"], "no_case")
            self.assertEqual(result["categories"]["out_of_sight"]["status"], "selected")
            self.assertEqual(result["categories"]["invalid_partial_crop"]["status"], "selected")
            for relative, sha in result["files_sha256"].items():
                self.assertEqual(digest(output / relative), sha)
            case = result["cases"][0]
            for relative in case["images"].values():
                image = cv2.imread(str(output / relative))
                self.assertIsNotNone(image)
                self.assertGreater(image.shape[0], 100)
            with np.load(output / case["aligned_predictions"], allow_pickle=False) as arrays:
                self.assertEqual(arrays["predicted"].shape[0], 5)
                self.assertEqual(arrays["family_order"].tolist(), list(review.FAMILIES))
                self.assertEqual(arrays["labels"][0], IGNORE)
                self.assertFalse(arrays["crop_valid"][0])
                np.testing.assert_array_equal(arrays["frame_indices"], np.arange(40))
            path = raw / case["video_file"]
            self.assertTrue(any(f["target"] == schema["out_of_sight_id"] for f in case["frames"]))
            self.assertTrue(any(not f["crop_valid"] for f in case["frames"]))
            self.assertLessEqual(len(case["frames"]), 6)
            descriptor = case["frames"][0]
            self.assertFalse(descriptor["bbox_finite"])
            self.assertEqual(descriptor["bbox"], [None] * 4)
            self.assertIsNone(descriptor["raw_margin_crop_sha256"])
            self.assertEqual(descriptor["native_frame_index"], descriptor["annotation_frame_index"])
            rgb = review.decode_frames(path, [f["native_frame_index"] for f in case["frames"]],
                                       manifest["native_fps"])
            import hashlib
            for frame in case["frames"]:
                self.assertEqual(hashlib.sha256(rgb[frame["native_frame_index"]].tobytes()).hexdigest(),
                                 frame["decoded_rgb_sha256"])

    def test_annotation_base_one_preserves_indices_and_decodes_native_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, features, raw, _, _ = self.fixture(root, frame_base=1)
            result = review.review(run, features, raw, root / "review", per_category=1)
            first = result["cases"][0]["frames"][0]
            self.assertEqual(first["annotation_frame_index"], 1)
            self.assertEqual(first["native_frame_index"], 0)
            with np.load(root / "review" / result["cases"][0]["aligned_predictions"], allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["frame_indices"], np.arange(1, 41))

    def test_no_error_buckets_are_explicit_and_rarity_uses_train_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, features, _, _, schema = self.fixture(Path(temporary), errors=False)
            data = review.collect(run, features)
            expected = np.zeros(len(schema["actions"]), dtype=int)
            for row in data["manifest"]["sequences"]:
                if row["split"] == "train":
                    y = load_sequence(features, row)["labels"]
                    expected += np.bincount(y[y != IGNORE], minlength=len(expected))
            np.testing.assert_array_equal(data["train_counts"], expected)
            cases, categories = review.select_cases(data)
            self.assertEqual(cases, [])
            self.assertTrue(all(v["status"] == "no_case" for v in categories.values()))
            self.assertTrue(all(v["case_ids"] == [] for v in categories.values()))

    def test_frame_or_mask_misalignment_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, features, _, _, _ = self.fixture(Path(temporary))
            evaluated = run / "main" / "tcn" / "seed0" / "stream" / "evaluation"
            row = read_json(evaluated / "evaluation.json")["sequences"][0]
            path = evaluated / row["prediction_file"]
            with np.load(path, allow_pickle=False) as file:
                arrays = {key: file[key] for key in file.files}
            arrays["frame_indices"][0] += 1
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "frame alignment differs"):
                review.collect(run, features)

    def test_manual_cause_hypotheses_remain_unverified_and_selection_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, features, _, _, _ = self.fixture(Path(temporary))
            data = review.collect(run, features)
            first, categories = review.select_cases(data, per_category=2)
            second, _ = review.select_cases(data, per_category=2)
            self.assertEqual(first, second)
            self.assertLessEqual(len(first), 18)
            self.assertTrue(categories["crowded_background"]["manual_causal_verification_needed"])
            self.assertTrue(categories["label_ambiguity"]["manual_causal_verification_needed"])
            for case in first:
                self.assertEqual(case["manual_review_status"], "pending")
                if "crowded_background" in case["category_evidence"]:
                    self.assertFalse(case["category_evidence"]["crowded_background"]["crowding_confirmed"])
                if "label_ambiguity" in case["category_evidence"]:
                    self.assertFalse(case["category_evidence"]["label_ambiguity"]["label_ambiguity_confirmed"])
            with self.assertRaisesRegex(ValueError, "bounded"):
                review.select_cases(data, per_category=7)

    def test_explicit_variant_comparison_is_not_hard_coded_to_five_families(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, features, _, _, _ = self.fixture(root)
            comparisons = []
            for name, family in (("matched_tcn", "tcn"), ("matched_transformer", "transformer")):
                base = run / "main" / family / "seed0"
                comparisons.append({
                    "name": name,
                    "family": family,
                    "seed": 0,
                    "evaluation": str(base / "stream" / "evaluation"),
                    "checkpoint": str(base / "fit" / "best.pt"),
                })
            data = review.collect(None, features, comparisons=comparisons, split="test")
            self.assertEqual(data["model_order"], ["matched_tcn", "matched_transformer"])
            cases, _ = review.select_cases(data, per_category=1)
            self.assertTrue(cases)
            sequence = next(iter(data["sequences"].values()))
            self.assertEqual(sequence["predicted"].shape[0], 2)


if __name__ == "__main__":
    unittest.main()
