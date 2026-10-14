"""Export native-FPS MOT ground truth and one immutable detection source for trackers."""

import csv
import math
import shutil
import time
from pathlib import Path

from poultry.common import digest, read_json, write_json


def export_tracking(raw_root, output, frame_index_base=0, detections_root=None,
                    out_of_video_policy="drop", resume=False):
    import cv2

    raw_root, output = Path(raw_root), Path(output)
    if isinstance(frame_index_base, bool) or not isinstance(frame_index_base, int) or frame_index_base < 0:
        raise ValueError("frame_index_base must be a nonnegative integer")
    if out_of_video_policy not in {"drop", "error"}:
        raise ValueError("out_of_video_policy must be drop or error")
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Tracking export output must be empty")
    sequence_names, records = [], []
    annotations = sorted((raw_root / "annotations").glob("*.csv"))
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    exclusions_path = output / "excluded_annotations.jsonl"
    (output / "exclusions").mkdir(exist_ok=True)
    for annotation in annotations:
        stem = annotation.stem
        video = raw_root / "videos" / f"{stem}.mp4"
        metadata_path = output / "detections" / f"{stem}.json"
        det_path = output / "detections" / f"{stem}.csv"
        sequence_exclusions = output / "exclusions" / f"{stem}.jsonl"
        previous_gt = output / "gt" / "BROILER-test" / stem / "gt" / "gt.txt"
        if resume and metadata_path.is_file() and all(
            path.is_file() for path in (det_path, sequence_exclusions, previous_gt)
        ):
            try:
                previous = read_json(metadata_path)
            except (OSError, ValueError):
                previous = {}
            if (previous.get("export_policy_version") == 2
                    and previous["source_frame_start"] == frame_index_base
                    and previous.get("out_of_video_policy", "drop") == out_of_video_policy
                    and previous["detection_source"] == (
                        "external_fixed_detector" if detections_root else "oracle_gt_boxes_score_1")
                    and (not detections_root or previous["detection_sha256"] == digest(
                        Path(detections_root) / f"{stem}.csv"))
                    and previous["annotation_sha256"] == digest(annotation)
                    and previous["video_sha256"] == (digest(video) if video.is_file() else None)
                    and previous["detection_sha256"] == digest(det_path)
                    and previous["gt_sha256"] == digest(previous_gt)
                    and previous["exclusions_sha256"] == digest(sequence_exclusions)):
                records.append(previous)
                sequence_names.append(stem)
                continue
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f"Cannot probe {stem}")
        width, height, length, fps = (
            cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            cap.get(cv2.CAP_PROP_FRAME_COUNT),
            cap.get(cv2.CAP_PROP_FPS),
        )
        cap.release()
        if not all(math.isfinite(v) and v > 0 for v in (width, height, length, fps)):
            raise ValueError(f"Invalid actual video bounds or dimensions: {stem}")
        if any(v != int(v) for v in (width, height, length)):
            raise ValueError(f"Noninteger video dimensions/frame count: {stem}")
        width, height, length = int(width), int(height), int(length)
        gt_dir = output / "gt" / "BROILER-test" / stem
        (gt_dir / "gt").mkdir(parents=True, exist_ok=True)
        (output / "detections").mkdir(exist_ok=True)
        skipped, before_start, past_eof, included, duplicate_rows = 0, 0, 0, 0, 0
        seen, ambiguous = set(), set()
        with annotation.open(newline="") as f:
            for row in csv.DictReader(f):
                key = int(row["frame"]), int(row["track"])
                if key in seen:
                    ambiguous.add(key)
                seen.add(key)
        gt_path = gt_dir / "gt" / "gt.txt"
        gt_temporary = gt_path.with_suffix(".txt.tmp")
        det_temporary = det_path.with_suffix(".csv.tmp")
        exclusions_temporary = sequence_exclusions.with_suffix(".jsonl.tmp")
        with (annotation.open(newline="") as f,
              gt_temporary.open("w") as gt,
              det_temporary.open("w", newline="") as det,
              exclusions_temporary.open("w") as exclusions):
            import json

            writer = csv.DictWriter(det, fieldnames=["frame", "x1", "y1", "x2", "y2", "score"])
            writer.writeheader()
            for line, row in enumerate(csv.DictReader(f), 2):
                raw_frame, track = int(row["frame"]), int(row["track"])
                frame = int(row["frame"]) - frame_index_base + 1
                if track < 0:
                    raise ValueError(f"Negative track identity: {stem}:{line}")
                if (raw_frame, track) in ambiguous:
                    duplicate_rows += 1
                    exclusions.write(json.dumps({
                        "sequence": stem, "annotation_line": line, "source_frame": raw_frame,
                        "source_track": track, "reason": "ambiguous_duplicate_frame_track",
                        "policy": "exclude_all_rows_for_duplicate_key",
                    }) + "\n")
                    continue
                if not (1 <= frame <= length):
                    if out_of_video_policy == "error":
                        raise ValueError(f"Annotation frame outside video: {stem}:{raw_frame}")
                    before_start += frame < 1
                    past_eof += frame > length
                    exclusions.write(json.dumps({
                        "sequence": stem, "annotation_line": line, "source_frame": raw_frame,
                        "source_track": track, "reason": "before_video_start" if frame < 1
                        else "after_video_end", "valid_source_frame_start": frame_index_base,
                        "valid_source_frame_end_exclusive": frame_index_base + length,
                    }) + "\n")
                    continue
                x1, y1, x2, y2 = [float(row[k]) if row[k].strip() else float("nan")
                                  for k in ("x1", "y1", "x2", "y2")]
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    skipped += 1
                    continue
                x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
                gt.write(f"{frame},{track + 1},{x1},{y1},{x2 - x1},{y2 - y1},1,1,1\n")
                writer.writerow(
                    {"frame": frame, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": 1.0}
                )
                included += 1
        (gt_dir / "seqinfo.ini").write_text(
            f"[Sequence]\nname={stem}\nimDir=img1\nframeRate={fps}\nseqLength={int(length)}\nimWidth={int(width)}\nimHeight={int(height)}\nimExt=.jpg\n"
        )
        if detections_root:
            shutil.copy2(Path(detections_root) / f"{stem}.csv", det_temporary)
        gt_temporary.replace(gt_path)
        det_temporary.replace(det_path)
        exclusions_temporary.replace(sequence_exclusions)
        metadata = {
            "name": stem,
            "width": int(width),
            "height": int(height),
            "num_frames": int(length),
            "fps": fps,
            "detection_sha256": digest(det_path),
            "export_policy_version": 2,
            "out_of_video_policy": out_of_video_policy,
            "exclusions_sha256": digest(sequence_exclusions),
            "invalid_gt_boxes_excluded": skipped,
            "annotation_sha256": digest(annotation),
            "video_sha256": digest(video) if video.is_file() else None,
            "gt_sha256": digest(gt_dir / "gt" / "gt.txt"),
            "gt_rows": included,
            "before_video_start_rows_excluded": before_start,
            "after_video_end_rows_excluded": past_eof,
            "ambiguous_duplicate_rows_excluded": duplicate_rows,
            "source_frame_start": frame_index_base,
            "source_frame_end_exclusive": frame_index_base + length,
            "frame_bounds_source": "actual_video_opencv_probe",
            "detection_source": "external_fixed_detector" if detections_root else "oracle_gt_boxes_score_1",
        }
        write_json(metadata_path, metadata)
        records.append(metadata)
        sequence_names.append(stem)
        write_json(output / "export_status.json", {
            "phase": "exporting", "sequences_completed": len(records),
            "sequences_total": len(annotations), "last_sequence": stem,
            "elapsed_seconds": time.perf_counter() - started,
        })
        print(f"Tracking export {len(records)}/{len(annotations)}: {stem}; "
              f"native_frames={length}, valid_boxes={included}, "
              f"out_of_video_excluded={before_start + past_eof}", flush=True)
    if not sequence_names:
        raise ValueError("No annotations found")
    with exclusions_path.open("w") as combined:
        for stem in sequence_names:
            with (output / "exclusions" / f"{stem}.jsonl").open() as stream:
                shutil.copyfileobj(stream, combined)
    (output / "seqmap.txt").write_text("name\n" + "\n".join(sequence_names) + "\n")
    write_json(
        output / "tracking_manifest.json",
        {
            "sequences": records,
            "frame_convention": "MOT 1-based; absolute pixel xyxy",
            "source_frame_index_base": frame_index_base,
            "out_of_video_policy": out_of_video_policy,
            "frame_indices_shifted": False,
            "duplicate_policy": "exclude_all_rows_for_ambiguous_frame_track_keys",
            "exclusions_sha256": digest(exclusions_path),
            "elapsed_seconds": time.perf_counter() - started,
            "detections": "external fixed detector"
            if detections_root
            else "ground-truth boxes: oracle association diagnostic, not detector performance",
            "mambamot": "optional; no verified public implementation; excluded from execution",
        },
    )
    write_json(output / "export_status.json", {"phase": "completed",
               "sequences_completed": len(records), "sequences_total": len(annotations),
               "elapsed_seconds": time.perf_counter() - started})
    return records
