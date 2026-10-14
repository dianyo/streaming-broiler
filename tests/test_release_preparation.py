import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from poultry.common import digest, load_config, read_json, write_json
from poultry.data.labels import LabelPolicy
from poultry.data.store import load_sequence
from poultry.preprocessing.prepare import prepare, read_annotations


class ReleasePreparationTests(unittest.TestCase):
    def fixture(self, root, frames=(0, 1, 2, 3), metadata=True):
        raw, splits = root / "raw", root / "splits"
        (raw / "annotations").mkdir(parents=True)
        splits.mkdir()
        stems = [f"{i:03d}_2_29_1920_001_1_01" for i in range(3)]
        for stem, track in zip(stems, (10, 20, 30)):
            self.annotation(raw, stem, track, frames, "Eat")
        for split, track in zip(("train", "val", "test"), (10, 20, 30)):
            write_json(splits / f"TAS_{split}_track_ids_v1.json", [str(track)])
        if metadata:
            self.metadata(raw, stems)
        config = load_config("configs/data.json")
        config.update(native_fps=5, sample_fps=5, min_sequence_seconds=0.2)
        return raw, splits, stems, config

    def annotation(self, raw, stem, track, frames, action):
        path = raw / "annotations" / f"{stem}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["frame", "track", "x1", "y1", "x2", "y2", "actions_ground", "postures_ground"]
            )
            for frame in frames:
                writer.writerow([frame, track, 0.1, 0.1, 0.5, 0.5, action, "Standing"])
        return path

    def metadata(self, raw, stems, fps=5):
        with (raw / "dataset_manifest.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stem", "video_nb_frames", "video_fps"])
            writer.writerows((stem, 4, fps) for stem in stems)

    def test_drop_outside_video_keeps_indices_and_logs_each_row_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, splits, stems, config = self.fixture(root, (-1, 0, 1, 2, 3, 4))
            output = root / "prepared"
            manifest = prepare(
                raw, output, config, load_config("configs/labels.json"), splits,
                require_videos=False,
            )
            self.assertEqual({r["split"] for r in manifest["sequences"]}, {"train", "val", "test"})
            for row in manifest["sequences"]:
                arrays = load_sequence(output, row)
                np.testing.assert_array_equal(arrays["frame_indices"], [0, 1, 2, 3])
                np.testing.assert_allclose(arrays["timestamps"], [0, 0.2, 0.4, 0.6])
            report = read_json(output / "filtering_report.json")
            self.assertEqual(report["events"]["out_of_video_rows"], 6)
            self.assertEqual(report["events"]["before_video_start_rows"], 3)
            self.assertEqual(report["events"]["after_video_end_rows"], 3)
            for stem in stems:
                self.assertEqual(
                    report["out_of_video_rows_per_video"][stem]["out_of_video_rows"], 2
                )
            bounds = manifest["annotation_bounds"]
            self.assertEqual(bounds["manifest_sha256"], digest(raw / "dataset_manifest.csv"))
            self.assertFalse(bounds["unknown_upper_bound"])
            self.assertFalse(bounds["frame_indices_shifted"])

    def test_direct_reader_is_strict_and_drop_does_not_hide_bad_keys(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, _, stems, _ = self.fixture(root, (-1, 0))
            path = raw / "annotations" / f"{stems[0]}.csv"
            labels = load_config("configs/labels.json")
            with self.assertRaisesRegex(ValueError, "outside video bounds"):
                read_annotations(path, LabelPolicy(labels))
            # Duplicates are rejected even when both rows would be dropped.
            with path.open("a") as f:
                f.write(path.read_text().splitlines()[1] + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_annotations(path, LabelPolicy(labels), (0, 4), "drop")
            path = self.annotation(raw, stems[0], -1, [-1], "Eat")
            with self.assertRaisesRegex(ValueError, "negative track"):
                read_annotations(path, LabelPolicy(labels), (0, 4), "drop")

    def test_official_iaa_exclusion_precedes_taxonomy_and_split_assignment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, splits, stems, config = self.fixture(root)
            holdout = "092_2_20_1920_001_1_01"
            self.annotation(raw, holdout, 10, [0, 1, 2, 3], "Dust_Bathing")
            self.metadata(raw, [*stems, holdout])
            output = root / "prepared"
            manifest = prepare(
                raw, output, config, load_config("configs/labels.json"), splits,
                require_videos=False,
            )
            self.assertEqual(len(manifest["sequences"]), 3)
            self.assertNotIn(holdout, {r["video_stem"] for r in manifest["sequences"]})
            self.assertEqual(read_json(output / "label_schema.json")["actions"], ["Eat"])
            self.assertTrue(manifest["split_definition"]["exclude_iaa_holdout"])
            self.assertEqual(
                manifest["split_definition"]["excluded_videos"][holdout],
                "official_iaa_holdout_video",
            )
            report = read_json(output / "filtering_report.json")
            self.assertEqual(report["events"]["official_iaa_holdout_video"], 1)
            self.assertEqual({r["track_id"] for r in manifest["sequences"]}, {10, 20, 30})

    def test_metadata_fps_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, splits, stems, config = self.fixture(root)
            self.metadata(raw, stems, fps=25)
            with self.assertRaisesRegex(ValueError, "annotation FPS"):
                prepare(
                    raw, root / "prepared", config, load_config("configs/labels.json"), splits,
                    require_videos=False,
                )

    def test_missing_metadata_records_unknown_upper_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, splits, _, config = self.fixture(root, metadata=False)
            manifest = prepare(
                raw, root / "prepared", config, load_config("configs/labels.json"), splits,
                require_videos=False,
            )
            bounds = manifest["annotation_bounds"]
            self.assertTrue(bounds["unknown_upper_bound"])
            self.assertIsNone(bounds["manifest_sha256"])
            self.assertTrue(
                all(v["end_frame_exclusive"] is None for v in bounds["videos"].values())
            )


if __name__ == "__main__":
    unittest.main()
