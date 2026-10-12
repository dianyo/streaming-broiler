"""Export native-FPS MOT ground truth and one immutable detection source for trackers."""

import csv
from pathlib import Path

from poultry.common import digest, write_json


def export_tracking(raw_root, output, frame_index_base=0, detections_root=None):
    import cv2

    raw_root, output = Path(raw_root), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Tracking export output must be empty")
    sequence_names, records = [], []
    for annotation in sorted((raw_root / "annotations").glob("*.csv")):
        stem = annotation.stem
        cap = cv2.VideoCapture(str(raw_root / "videos" / f"{stem}.mp4"))
        if not cap.isOpened():
            raise ValueError(f"Cannot probe {stem}")
        width, height, length, fps = (
            cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            cap.get(cv2.CAP_PROP_FRAME_COUNT),
            cap.get(cv2.CAP_PROP_FPS),
        )
        cap.release()
        gt_dir = output / "gt" / "BROILER-test" / stem
        (gt_dir / "gt").mkdir(parents=True)
        (output / "detections").mkdir(exist_ok=True)
        detections, skipped = [], 0
        with annotation.open(newline="") as f, (gt_dir / "gt" / "gt.txt").open("w") as gt:
            for row in csv.DictReader(f):
                frame = int(row["frame"]) - frame_index_base + 1
                x1, y1, x2, y2 = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
                if not (1 <= frame <= length):
                    raise ValueError(f"Annotation frame outside video: {stem}:{frame}")
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    skipped += 1
                    continue
                x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
                gt.write(f"{frame},{int(row['track']) + 1},{x1},{y1},{x2 - x1},{y2 - y1},1,1,1\n")
                detections.append(
                    {"frame": frame, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": 1.0}
                )
        (gt_dir / "seqinfo.ini").write_text(
            f"[Sequence]\nname={stem}\nimDir=img1\nframeRate={fps}\nseqLength={int(length)}\nimWidth={int(width)}\nimHeight={int(height)}\nimExt=.jpg\n"
        )
        det_path = output / "detections" / f"{stem}.csv"
        if detections_root:
            import shutil

            shutil.copy2(Path(detections_root) / f"{stem}.csv", det_path)
        else:
            with det_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["frame", "x1", "y1", "x2", "y2", "score"])
                writer.writeheader()
                writer.writerows(detections)
        metadata = {
            "name": stem,
            "width": int(width),
            "height": int(height),
            "num_frames": int(length),
            "fps": fps,
            "detection_sha256": digest(det_path),
            "invalid_gt_boxes_excluded": skipped,
        }
        write_json(output / "detections" / f"{stem}.json", metadata)
        records.append(metadata)
        sequence_names.append(stem)
    if not sequence_names:
        raise ValueError("No annotations found")
    (output / "seqmap.txt").write_text("name\n" + "\n".join(sequence_names) + "\n")
    write_json(
        output / "tracking_manifest.json",
        {
            "sequences": records,
            "frame_convention": "MOT 1-based; absolute pixel xyxy",
            "detections": "external fixed detector"
            if detections_root
            else "ground-truth boxes: oracle association diagnostic, not detector performance",
            "mambamot": "optional; no verified public implementation; excluded from execution",
        },
    )
    return records
