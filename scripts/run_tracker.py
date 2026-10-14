#!/usr/bin/env python3
"""Standalone adapter so legacy trackers can run in their own environment."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import ModuleType, SimpleNamespace

# Apply the cap before NumPy/OpenBLAS or upstream Torch initializes thread pools.
THREADS = max(1, min(4, int(os.environ.get("POULTRY_TRACKING_THREADS", "1"))))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = str(THREADS)

import numpy as np


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracker", choices=["bytetrack", "ocsort"], required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="Reuse only hash-verified completed outputs")
    a = p.parse_args()
    config, meta = json.loads(a.config.read_text()), json.loads(a.metadata.read_text())
    checksum = sha256(a.detections)
    if checksum != meta["detection_sha256"]:
        raise ValueError("Fixed detections changed after export")
    revision = subprocess.check_output(
        ["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True
    ).strip()
    metadata_path = a.output.with_suffix(".metadata.json")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    lock = a.output.with_suffix(".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another process already owns this tracker output: {a.output}")
    if a.output.exists():
        if a.resume and metadata_path.is_file():
            previous = json.loads(metadata_path.read_text())
            if (previous["fixed_detection_sha256"] == checksum
                    and previous["upstream_commit"] == revision
                    and previous.get("metadata_sha256") == sha256(a.metadata)
                    and previous["config"] == config[a.tracker]
                    and previous.get("output_sha256") == sha256(a.output)):
                print(f"Verified completed {a.tracker}: {meta['name']}", flush=True)
                return
        raise FileExistsError(f"Existing output is not a verified resumable result: {a.output}")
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
        # Import the untouched tracker sources as a package without executing yolox's
        # detector-training initializer (which imports torchvision and detector APIs).
        namespace = ModuleType("yolox")
        namespace.__path__ = [str(a.repo.resolve() / "yolox")]
        sys.modules["yolox"] = namespace
        from yolox.tracker.byte_tracker import BYTETracker

        import torch

        torch.set_num_threads(THREADS)

        tracker = BYTETracker(SimpleNamespace(**config["bytetrack"]), frame_rate=round(meta["fps"]))
    else:
        from trackers.ocsort_tracker.ocsort import OCSort

        tracker = OCSort(**config["ocsort"])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    last_status, output_rows = -math.inf, 0
    status_path = a.output.with_suffix(".status.json")
    temporary = a.output.with_suffix(".txt.tmp")
    with temporary.open("w") as f:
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
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x1 >= x2 or y1 >= y2:
                    raise ValueError(f"Tracker returned an invalid box at frame {frame}")
                f.write(f"{frame},{identity},{x1},{y1},{x2 - x1},{y2 - y1},1,-1,-1,-1\n")
                output_rows += 1
            now = time.perf_counter()
            if now - last_status >= 2:
                atomic_json(status_path, {
                    "phase": "tracking", "tracker": a.tracker, "sequence": meta["name"],
                    "frames_completed": frame, "frames_total": meta["num_frames"],
                    "elapsed_seconds": now - start,
                    "native_frame_fps": frame / max(now - start, 1e-9),
                })
                last_status = now
    elapsed = time.perf_counter() - start
    temporary.replace(a.output)
    atomic_json(metadata_path, {
                "tracker": a.tracker,
                "upstream_commit": revision,
                "config": config[a.tracker],
                "fixed_detection_sha256": checksum,
                "elapsed_seconds": elapsed,
                "fps": meta["num_frames"] / elapsed,
                "frames_processed": meta["num_frames"],
                "output_rows": output_rows,
                "output_sha256": sha256(a.output),
                "metadata_sha256": sha256(a.metadata),
                "threads": THREADS,
                "detection_source": meta.get("detection_source", "unspecified"),
                "execution": "unmodified upstream association sources; detector initializer bypassed"
                if a.tracker == "bytetrack" else "unmodified upstream association sources",
                "detection_note": "All trackers consume this identical file; detection compute excluded.",
            })
    atomic_json(status_path, {"phase": "completed", "tracker": a.tracker,
                "sequence": meta["name"], "frames_completed": meta["num_frames"],
                "elapsed_seconds": elapsed})
    print(f"{a.tracker}: {meta['name']}, {meta['num_frames']} frames, "
          f"{output_rows} boxes, {meta['num_frames'] / elapsed:.1f} association FPS", flush=True)


if __name__ == "__main__":
    main()
