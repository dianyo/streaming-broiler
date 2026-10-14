import csv
import hashlib
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from poultry.common import digest, read_json
from poultry.tracking.export import export_tracking


class ProbeVideo:
    def __init__(self, path):
        pass

    def isOpened(self):
        return True

    def get(self, key):
        return {1: 100, 2: 50, 3: 4, 4: 25}[key]

    def release(self):
        pass


PROBE = types.SimpleNamespace(VideoCapture=ProbeVideo, CAP_PROP_FRAME_WIDTH=1,
                             CAP_PROP_FRAME_HEIGHT=2, CAP_PROP_FRAME_COUNT=3, CAP_PROP_FPS=4)


class TrackingReleaseTests(unittest.TestCase):
    def fixture(self, root):
        raw = root / "raw"
        (raw / "annotations").mkdir(parents=True)
        (raw / "videos").mkdir()
        (raw / "videos" / "sequence.mp4").write_bytes(b"fake probe fixture video")
        with (raw / "annotations" / "sequence.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["frame", "track", "x1", "y1", "x2", "y2"])
            writer.writeheader()
            for frame, track in [(-1, 0), (0, 0), (1, 0), (1, 0), (3, 0), (4, 0)]:
                writer.writerow(dict(frame=frame, track=track, x1=0.1, y1=0.2, x2=0.3, y2=0.4))
        return raw

    def test_bounds_preserve_absolute_frames_and_exclude_both_ambiguous_rows(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict("sys.modules", {"cv2": PROBE}):
            root = Path(temporary)
            raw, output = self.fixture(root), root / "export"
            records = export_tracking(raw, output)
            record = records[0]
            rows = (output / "gt" / "BROILER-test" / "sequence" / "gt" / "gt.txt").read_text().splitlines()
            self.assertEqual([int(row.split(",")[0]) for row in rows], [1, 4])
            self.assertEqual([float(v) for v in rows[0].split(",")[2:6]], [10, 10, 20, 10])
            self.assertEqual(record["before_video_start_rows_excluded"], 1)
            self.assertEqual(record["after_video_end_rows_excluded"], 1)
            self.assertEqual(record["ambiguous_duplicate_rows_excluded"], 2)
            self.assertEqual(record["video_sha256"], digest(raw / "videos" / "sequence.mp4"))
            excluded = [json.loads(line) for line in (output / "excluded_annotations.jsonl").read_text().splitlines()]
            self.assertEqual(len(excluded), 4)
            self.assertEqual(sorted(r["source_frame"] for r in excluded), [-1, 1, 1, 4])
            self.assertEqual(read_json(output / "export_status.json")["phase"], "completed")
            self.assertFalse(read_json(output / "tracking_manifest.json")["frame_indices_shifted"])

    def test_strict_bounds_reject_and_resumable_export_repairs_changed_detection_file(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict("sys.modules", {"cv2": PROBE}):
            root = Path(temporary)
            raw = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "outside video"):
                export_tracking(raw, root / "strict", out_of_video_policy="error")
            output = root / "export"
            records = export_tracking(raw, output)
            path = output / "detections" / "sequence.csv"
            path.write_text("mutated fixture\n")
            resumed = export_tracking(raw, output, resume=True)
            self.assertEqual(resumed[0]["detection_sha256"], records[0]["detection_sha256"])
            self.assertEqual(digest(path), records[0]["detection_sha256"])
            path.unlink()
            export_tracking(raw, output, resume=True)
            self.assertEqual(digest(path), records[0]["detection_sha256"])
            gt_path = output / "gt" / "BROILER-test" / "sequence" / "gt" / "gt.txt"
            gt_digest = digest(gt_path)
            with self.assertRaisesRegex(ValueError, "outside video"):
                export_tracking(raw, output, resume=True, out_of_video_policy="error")
            self.assertEqual(digest(path), records[0]["detection_sha256"])
            self.assertEqual(digest(gt_path), gt_digest)

    def test_adapter_rejects_mutated_detection_before_importing_upstream_tracker(self):
        spec = importlib.util.spec_from_file_location("tracker_adapter_test", "scripts/run_tracker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            detections = root / "detections.csv"
            detections.write_text("frame,x1,y1,x2,y2,score\n1,0,0,1,1,1\n")
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"detection_sha256": hashlib.sha256(b"original").hexdigest()}))
            config = root / "config.json"
            config.write_text("{}")
            argv = ["run_tracker.py", "--tracker", "bytetrack", "--repo", str(root / "missing_repo"),
                    "--detections", str(detections), "--metadata", str(metadata),
                    "--config", str(config), "--output", str(root / "result.txt")]
            with mock.patch("sys.argv", argv), mock.patch.object(module.subprocess, "check_output") as git:
                with self.assertRaisesRegex(ValueError, "Fixed detections changed"):
                    module.main()
                git.assert_not_called()


if __name__ == "__main__":
    unittest.main()
