#!/usr/bin/env python3
"""Standalone adapter so legacy trackers can run in their own environment."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracker", choices=["bytetrack", "ocsort"], required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    config, meta = json.loads(a.config.read_text()), json.loads(a.metadata.read_text())
    checksum = hashlib.sha256(a.detections.read_bytes()).hexdigest()
    if checksum != meta["detection_sha256"]:
        raise ValueError("Fixed detections changed after export")
    if a.output.exists():
        raise FileExistsError(a.output)
    sys.path.insert(0, str(a.repo.resolve()))
    data = defaultdict(list)
    with a.detections.open() as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            values = [float(row[k]) for k in ("x1", "y1", "x2", "y2", "score")]
            if (
                not 1 <= frame <= meta["num_frames"]
                or not np.isfinite(values).all()
                or not 0 <= values[-1] <= 1
                or values[0] >= values[2]
                or values[1] >= values[3]
            ):
                raise ValueError("Invalid canonical detections")
            data[frame].append(values)
    if a.tracker == "bytetrack":
        from yolox.tracker.byte_tracker import BYTETracker

        tracker = BYTETracker(SimpleNamespace(**config["bytetrack"]), frame_rate=round(meta["fps"]))
    else:
        from trackers.ocsort_tracker.ocsort import OCSort

        tracker = OCSort(**config["ocsort"])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with a.output.open("w") as f:
        for frame in range(1, meta["num_frames"] + 1):
            detections = np.array(data[frame], dtype=np.float32).reshape(-1, 5)
            tracks = tracker.update(
                detections, (meta["height"], meta["width"]), (meta["height"], meta["width"])
            )
            for track in tracks:
                bbox, identity = (
                    (track.tlbr, track.track_id)
                    if a.tracker == "bytetrack"
                    else (track[:4], int(track[4]))
                )
                x1, y1, x2, y2 = map(float, bbox)
                f.write(f"{frame},{identity},{x1},{y1},{x2 - x1},{y2 - y1},1,-1,-1,-1\n")
    elapsed = time.perf_counter() - start
    revision = subprocess.check_output(
        ["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True
    ).strip()
    a.output.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "tracker": a.tracker,
                "upstream_commit": revision,
                "config": config[a.tracker],
                "fixed_detection_sha256": checksum,
                "elapsed_seconds": elapsed,
                "fps": meta["num_frames"] / elapsed,
                "detection_note": "All trackers consume this identical file; detection compute excluded.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
