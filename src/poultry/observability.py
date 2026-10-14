"""Local training telemetry; TensorBoard is imported only when explicitly enabled."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

from poultry.common import read_json, write_json


class TrainingObserver:
    """Throttled progress snapshots and durable lifecycle events for one run."""

    def __init__(self, output, config, resume=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        settings = config.get("observability", {})
        self.interval = float(settings.get("progress_interval_seconds", 2.0))
        if not math.isfinite(self.interval) or self.interval < 0:
            raise ValueError("observability.progress_interval_seconds must be finite and nonnegative")
        self.started = time.perf_counter()
        self.last_write = -math.inf
        self.writer = None
        self.progress_writer = None
        previous = {}
        if resume and (self.output / "status.json").is_file():
            try:
                previous = read_json(self.output / "status.json")
            except (OSError, ValueError):
                pass  # Checkpoints, rather than telemetry, are authoritative for resume.
            if not isinstance(previous, dict):
                previous = {}
        self.previous_elapsed = previous.get("elapsed_seconds", 0.0)
        if (not isinstance(self.previous_elapsed, (float, int))
                or not math.isfinite(self.previous_elapsed) or self.previous_elapsed < 0):
            self.previous_elapsed = 0.0
        self.state = {
            "format_version": 1,
            "run_directory": str(self.output.resolve()),
            "family": config.get("model", {}).get("family"),
            "seed": config["training"]["seed"],
            "pid": os.getpid(),
            "phase": "initializing",
            "resumed": bool(resume),
            "resume_checkpoint": str(Path(resume).resolve()) if resume else None,
            "epochs_requested": config["training"]["epochs"],
            "epochs_completed": 0,
            "session_chunks_completed": 0,
            "session_frames_processed": 0,
        }
        directory = os.environ.get("POULTRY_TENSORBOARD_DIR") or settings.get("tensorboard_dir")
        if directory:
            identity = hashlib.sha256(str(self.output.resolve()).encode()).hexdigest()[:10]
            name = settings.get("run_name") or (
                f"{self.state['family']}/seed_{self.state['seed']}/{self.output.name}-{identity}"
            )
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("observability.run_name must be a relative path without '..'")
            self.state["tensorboard_directory"] = str((Path(directory) / relative).resolve())
        self.event("resumed" if resume else "started", force=True)

    def enable_tensorboard(self):
        directory = self.state.get("tensorboard_directory")
        if directory:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise ImportError(
                    "TensorBoard logging requested; install the observability extra with "
                    "uv pip install -e '.[observability]'"
                ) from error
            # Resume at the checkpoint epoch, hiding any later discarded scalar history.
            self.writer = SummaryWriter(
                directory, flush_secs=5, purge_step=self.state.get("epochs_completed", 0)
            )
            self.progress_writer = SummaryWriter(
                str(Path(directory) / "progress"), flush_secs=5,
                purge_step=self.state.get("chunks_completed", 0) + 1,
            )
            self.writer.add_text("run/directory", self.state["run_directory"], 0)
            self.writer.add_text("run/config", json.dumps(self.config, sort_keys=True), 0)

    def initialize(self, config, start_epoch=0, **fields):
        self.config = config
        self.state.update(epochs_completed=start_epoch, **fields)
        self.enable_tensorboard()
        self.event("initialized", force=True)

    def progress(self, force=False, **fields):
        self.state.update(fields)
        now = time.perf_counter()
        if force or now - self.last_write >= self.interval:
            session_elapsed = now - self.started
            self.state.update(
                updated_at_unix=time.time(),
                session_elapsed_seconds=session_elapsed,
                elapsed_seconds=self.previous_elapsed + session_elapsed,
                session_frames_per_second=self.state["session_frames_processed"]
                / max(session_elapsed, 1e-9),
            )
            write_json(self.output / "status.json", self.state)
            self.last_write = now
            if self.progress_writer is not None:
                step = self.state["chunks_completed"]
                for key in ("session_frames_per_second", "elapsed_seconds"):
                    self.progress_writer.add_scalar(f"progress/{key}", self.state[key], step)
                for key in ("epoch", "sequence_index", "chunk_index", "train_ce_per_frame",
                            "gradient_norm", "learning_rate", "training_peak_gpu_bytes",
                            "batch_size", "batch_index", "active_batch_sequences"):
                    if self.state.get(key) is not None:
                        self.progress_writer.add_scalar(f"progress/{key}", self.state[key], step)

    def event(self, kind, force=True, **fields):
        self.progress(force=force, **fields)
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": kind, **self.state}, allow_nan=False) + "\n")

    def epoch(self, entry, **fields):
        if self.writer is not None:
            step = entry["epoch"]
            for key in ("supervised_ce_per_frame", "train_supervised_loss_per_frame",
                        "learning_rate", "gradient_norm", "train_seconds", "validation_seconds",
                        "train_frames_per_second", "training_peak_gpu_bytes", "elapsed_seconds",
                        "batch_size", "optimizer_updates", "train_padding_frames"):
                if entry.get(key) is not None:
                    self.writer.add_scalar(f"train/{key}", entry[key], step)
            for key, tag in (("training_peak_gpu_bytes", "gpu_peak_allocated_mib"),
                             ("training_peak_gpu_reserved_bytes", "gpu_peak_reserved_mib"),
                             ("gpu_free_bytes", "gpu_free_mib")):
                if entry.get(key) is not None:
                    self.writer.add_scalar(f"train/{tag}", entry[key] / 2**20, step)
            for key, value in entry["validation"].items():
                self.writer.add_scalar(f"validation/{key}", value, step)
            self.writer.add_scalar("validation/frames_per_second",
                                   entry["validation_frames_per_second"], step)
            self.writer.flush()
        self.event("epoch_completed", epoch_metrics=entry, **fields)

    def finish(self, **fields):
        self.event("completed", phase="completed", **fields)

    def fail(self, error):
        self.event(
            "failed", phase="failed",
            failure={"type": type(error).__name__, "message": str(error),
                     "traceback": "".join(traceback.format_exception(error))},
        )

    def close(self):
        if self.writer is not None:
            self.writer.close()
        if self.progress_writer is not None:
            self.progress_writer.close()
