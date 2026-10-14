#!/usr/bin/env python3
"""Run hash-checked native-FPS oracle association and TrackEval, with bounded CPU workers."""

import argparse
import concurrent.futures
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from run_tracker import atomic_json, sha256


def finalize_proof(output):
    """Attach environment/source evidence and separate percentage scores from counts."""
    path = Path(output) / "research_proof.json"
    proof = json.loads(path.read_text())
    metrics = proof.get("metrics", proof["metrics_percent"])
    proof["metrics"] = metrics
    proof["metrics_percent"] = {tracker: {key: values[key] for key in ("HOTA", "IDF1", "MOTA")}
                                for tracker, values in metrics.items()}
    proof["metric_units"] = {"HOTA": "percent", "IDF1": "percent", "MOTA": "percent",
                             "count_fields": "counts", "association_frames_per_second": "frames/second"}
    environment = Path("artifacts/environment/tracking.json")
    proof["environment"] = json.loads(environment.read_text())
    proof["environment_freeze_sha256"] = sha256("artifacts/environment/tracking.freeze.txt")
    proof["source_snapshot_at_report"] = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "sha256": {name: sha256(name) for name in (
            "scripts/run_tracker.py", "scripts/run_trackeval.py", "scripts/run_tracking_experiments.py",
            "scripts/setup_tracking.sh", "src/poultry/tracking/export.py")},
    }
    proof["final_session_wall_seconds"] = proof["elapsed_seconds"]
    proof["timing_note"] = (
        "Association loop includes tracker updates, MOT output writes and throttled progress; "
        "imports, input loading, detector compute and evaluation are excluded. "
        "Per-video times persist across verified resumes; wall time covers final driver session."
    )
    atomic_json(path, proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=Path("data/remote/tracking"))
    parser.add_argument("--output", type=Path, default=Path("runs/tracking"))
    parser.add_argument("--config", type=Path, default=Path("configs/tracking.json"))
    parser.add_argument("--third-party", type=Path, default=Path("third_party"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--uv", type=Path, default=Path(".tools/uv"))
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be 1 through 4")
    manifest_path = args.export / "tracking_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["detections"] != "ground-truth boxes: oracle association diagnostic, not detector performance":
        parser.error("This experiment driver requires explicit oracle boxes; use the tracker adapter for detector files")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "driver.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another tracking driver already owns this result directory")
    logdir = args.output / "logs"
    logdir.mkdir(exist_ok=True)
    uv = str(args.uv.resolve())
    # Retain the virtual environment path, rather than resolving its Python symlink.
    interpreter = sys.executable
    environment = dict(os.environ, POULTRY_TRACKING_THREADS="1", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.perf_counter()
    state = {"phase": "association", "tasks_completed": 0,
             "tasks_total": len(manifest["sequences"]) * 2, "workers": args.workers,
             "sequence_count": len(manifest["sequences"]),
             "native_frames_per_tracker": sum(s["num_frames"] for s in manifest["sequences"]),
             "detection_source": manifest["detections"], "pid": os.getpid()}
    status_path = args.output / "status.json"
    atomic_json(status_path, state)
    revisions = {}
    for label, folder in (("bytetrack", "ByteTrack"), ("ocsort", "OC_SORT"), ("trackeval", "TrackEval")):
        revisions[label] = subprocess.check_output(
            ["git", "-C", str(args.third_party / folder), "rev-parse", "HEAD"], text=True
        ).strip()
    tasks = []
    for sequence in manifest["sequences"]:
        stem = sequence["name"]
        for tracker, folder in (("bytetrack", "ByteTrack"), ("ocsort", "OC_SORT")):
            output = args.output / "trackers" / "BROILER-test" / tracker / "data" / f"{stem}.txt"
            command = [uv, "run", "--no-project", "--python", interpreter,
                       "scripts/run_tracker.py", "--tracker", tracker,
                       "--repo", str(args.third_party / folder),
                       "--detections", str(args.export / "detections" / f"{stem}.csv"),
                       "--metadata", str(args.export / "detections" / f"{stem}.json"),
                       "--config", str(args.config), "--output", str(output), "--resume"]
            tasks.append((tracker, stem, command, output))
    atomic_json(args.output / "experiment_plan.json", {
        "commands": [t[2] for t in tasks], "upstream_revisions": revisions,
        "export_manifest_sha256": sha256(manifest_path), "config_sha256": sha256(args.config),
        "thread_cap_per_worker": 1, "workers": args.workers,
    })

    def execute(task):
        tracker, stem, command, output = task
        with (logdir / f"{tracker}_{stem}.log").open("w") as stream:
            subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return tracker, stem, json.loads(output.with_suffix(".metadata.json").read_text())

    results = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                try:
                    tracker, stem, metadata = future.result()
                except BaseException:
                    for pending in futures:
                        pending.cancel()
                    raise
                results.append({"sequence": stem, **metadata})
                state.update(tasks_completed=len(results), last_sequence=stem, last_tracker=tracker,
                             elapsed_seconds=time.perf_counter() - started)
                atomic_json(status_path, state)
                with (args.output / "events.jsonl").open("a") as stream:
                    stream.write(json.dumps({"event": "association_completed", **state}) + "\n")
                print(f"Association {len(results)}/{len(tasks)}: {tracker} {stem}; "
                      f"{metadata['fps']:.1f} FPS", flush=True)
        state.update(phase="evaluation", elapsed_seconds=time.perf_counter() - started)
        atomic_json(status_path, state)
        evaluation = [uv, "run", "--no-project", "--python", interpreter,
                      "scripts/run_trackeval.py", "--repo", str(args.third_party / "TrackEval"),
                      "--gt", str(args.export / "gt"),
                      "--trackers", str(args.output / "trackers"),
                      "--seqmap", str(args.export / "seqmap.txt"), "--workers", str(args.workers)]
        atomic_json(args.output / "trackeval_command.json", evaluation)
        with (logdir / "trackeval.log").open("w") as stream:
            subprocess.run(evaluation, env=environment, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        metrics = {}
        for tracker in ("bytetrack", "ocsort"):
            folder = args.output / "trackers" / "BROILER-test" / tracker
            summary = folder / "pedestrian_summary.txt"
            lines = summary.read_text().splitlines()
            values = dict(zip(lines[0].split(), map(float, lines[1].split())))
            items = [r for r in results if r["tracker"] == tracker]
            metrics[tracker] = {
                **values, "association_frames_per_second": sum(r["frames_processed"] for r in items)
                / sum(r["elapsed_seconds"] for r in items),
                "association_seconds": sum(r["elapsed_seconds"] for r in items),
                "summary_sha256": sha256(summary),
                "detailed_sha256": sha256(folder / "pedestrian_detailed.csv"),
            }
        atomic_json(args.output / "research_proof.json", {
            "status": "completed", "scope": "native-FPS oracle-box association diagnostic",
            "sequence_count": len(manifest["sequences"]),
            "native_frames_per_tracker": state["native_frames_per_tracker"],
            "gt_rows": sum(r["gt_rows"] for r in manifest["sequences"]),
            "excluded_annotation_rows": {key: sum(r.get(key, 0) for r in manifest["sequences"])
                for key in ("invalid_gt_boxes_excluded", "before_video_start_rows_excluded",
                            "after_video_end_rows_excluded", "ambiguous_duplicate_rows_excluded")},
            "export_manifest_sha256": sha256(manifest_path),
            "config_sha256": sha256(args.config), "upstream_revisions": revisions,
            "metrics_percent": metrics, "sequences": results,
            "elapsed_seconds": time.perf_counter() - started,
            "limitations": ["Oracle GT boxes scored 1; detector quality and compute are excluded",
                            "Association defaults are untuned on this dataset",
                            "All released videos form this independent diagnostic, not TAS test selection",
                            "CPU association throughput is not Jetson deployment timing",
                            "MambaMOT excluded: no verified public implementation"],
        })
        finalize_proof(args.output)
        state.update(phase="completed", elapsed_seconds=time.perf_counter() - started, metrics=metrics)
        atomic_json(status_path, state)
        print(json.dumps(metrics, indent=2), flush=True)
    except BaseException as error:
        state.update(phase="failed", error=str(error), traceback=traceback.format_exc())
        atomic_json(status_path, state)
        raise


if __name__ == "__main__":
    main()
