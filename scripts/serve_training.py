#!/usr/bin/env python3
"""Serve a shared TensorBoard UI and sample host GPUs independently of training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from poultry.common import write_json


def sample_gpus():
    """One batched nvidia-smi query for the whole host, with no training synchronization."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,"
         "power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=3, check=True,
    )
    metrics = ("utilization_percent", "memory_used_mib", "memory_total_mib",
               "power_watts", "temperature_celsius")
    rows = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        values = {"index": int(row[0]), "uuid": row[1]}
        for key, value in zip(metrics, row[2:]):
            try:
                number = float(value)
            except ValueError:
                continue  # Unsupported sensor fields such as [N/A] are not zero readings.
            if math.isfinite(number):
                values[key] = number
        rows.append(values)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path,
                        default=os.environ.get("POULTRY_TENSORBOARD_DIR"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--gpu-only", action="store_true",
                        help="Sample into an already running TensorBoard's log directory")
    args = parser.parse_args()
    if args.logdir is None:
        parser.error("Set --logdir or POULTRY_TENSORBOARD_DIR")
    if not math.isfinite(args.interval) or not 1 <= args.interval <= 5:
        parser.error("--interval must be between 1 and 5 seconds")
    from torch.utils.tensorboard import SummaryWriter

    args.logdir.mkdir(parents=True, exist_ok=True)
    hardware = args.logdir / "_hardware" / socket.gethostname()
    hardware.mkdir(parents=True, exist_ok=True)
    # Ensure only one sampling process writes hardware data for a central logdir.
    import fcntl

    lock = (hardware / "sampler.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"A GPU sampler already owns {hardware}")
    process = None
    writer = SummaryWriter(str(hardware), flush_secs=5)
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        if not args.gpu_only:
            process = subprocess.Popen(
                [sys.executable, "-m", "tensorboard.main", "--logdir", str(args.logdir),
                 "--host", args.host, "--port", str(args.port)],
            )
            print(f"TensorBoard: http://{args.host}:{args.port}", flush=True)
        while running:
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"TensorBoard exited with status {process.returncode}")
            started = time.monotonic()
            timestamp = time.time()
            snapshot = {"timestamp": timestamp, "host": socket.gethostname(), "pid": os.getpid()}
            try:
                snapshot["gpus"] = sample_gpus()
                snapshot["status"] = "sampling"
                for gpu in snapshot["gpus"]:
                    for key, value in gpu.items():
                        if key not in {"index", "uuid"}:
                            writer.add_scalar(f"gpu_{gpu['index']}/{key}", value,
                                              int(timestamp), walltime=timestamp)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                snapshot.update(status="unavailable", error=str(error), gpus=[])
            write_json(hardware / "status.json", snapshot)
            with (hardware / "samples.jsonl").open("a") as stream:
                stream.write(json.dumps(snapshot, allow_nan=False) + "\n")
            # Signal handlers end the loop within 200ms without busy-polling nvidia-smi.
            until = started + args.interval
            while running and time.monotonic() < until:
                time.sleep(min(0.2, max(0, until - time.monotonic())))
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        writer.close()
        lock.close()


if __name__ == "__main__":
    main()
