#!/usr/bin/env python3
"""Collect TensorBoard trajectories and paper-facing training metadata.

The full paper archiver intentionally retains checkpoints and predictions.  This
script creates a much smaller, portable bundle for plotting and documenting
training: raw event files, compact run metadata, CSV exports, and checksums.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT / "artifacts/paper_training_trajectories"
COPY_BUFFER_BYTES = 8 * 1024 * 1024
RUN_METADATA_NAMES = {
    "events.jsonl",
    "history.json",
    "resolved_config.json",
    "run.json",
    "status.json",
    "training_summary.json",
}
SWEEP_SUMMARY_NAMES = {
    "summary.csv",
    "summary.json",
    "sweep_plan.json",
    "sweep_status.json",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(COPY_BUFFER_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def stable_copy(source: Path, destination: Path, attempts: int = 4) -> None:
    """Copy a file only across an interval in which size and mtime stay stable."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_before = None
    last_after = None
    for _ in range(attempts):
        before = source.stat()
        with source.open("rb") as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst, COPY_BUFFER_BYTES)
        after = source.stat()
        last_before = (before.st_size, before.st_mtime_ns)
        last_after = (after.st_size, after.st_mtime_ns)
        if last_before == last_after and destination.stat().st_size == after.st_size:
            shutil.copystat(source, destination)
            return
    raise RuntimeError(
        f"Source changed during {attempts} snapshot attempts: {source} "
        f"({last_before} -> {last_after})"
    )


def write_csv(path: Path, rows: list[dict], preferred_fields: tuple[str, ...] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    discovered = {key for row in rows for key in row}
    fields = [field for field in preferred_fields if field in discovered]
    fields.extend(sorted(discovered - set(fields)))
    with path.open("w", newline="") as stream:
        if not fields:
            return
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scalar_leaves(value, prefix: str = "") -> dict:
    """Flatten scalar JSON leaves while deliberately skipping arrays."""
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(scalar_leaves(child, name))
    elif value is None or isinstance(value, (str, bool, int, float)):
        result[prefix] = value
    return result


def run_id_for_metadata(path: Path, metadata_root: Path) -> str:
    relative = path.parent.relative_to(metadata_root)
    if relative.name == "fit":
        relative = relative.parent
    return relative.as_posix()


def paper_scope(run_id: str) -> str:
    if run_id.startswith("overnight_capacity/core/"):
        return "overnight_core"
    if run_id.startswith("overnight_capacity/interval/"):
        return "overnight_interval"
    return "other"


def infer_model_name(run_id: str, family: str | None) -> str:
    parts = Path(run_id).parts
    if len(parts) >= 2 and parts[-1].startswith("seed"):
        return parts[-2]
    return family or (parts[-1] if parts else "")


def tensorboard_location_for(run_id: str, tensorboard_root: Path) -> tuple[int, int, str]:
    candidate = tensorboard_root / "training" / run_id
    events = sorted(candidate.glob("events.out.tfevents.*")) if candidate.is_dir() else []
    return len(events), sum(path.stat().st_size for path in events), (
        f"raw/tensorboard/training/{run_id}" if events else ""
    )


def planned_runs(metadata_root: Path) -> dict[str, dict]:
    plan = read_json(metadata_root / "overnight_capacity/sweep_plan.json", {}) or {}
    result = {}
    for entry in plan.get("runs", []):
        config = entry.get("config", {})
        run_id = config.get("observability", {}).get("run_name")
        if run_id:
            result[run_id] = entry
    return result


def make_run_index(metadata_root: Path, tensorboard_root: Path) -> list[dict]:
    planned = planned_runs(metadata_root)
    rows_by_id = {}
    for run_path in sorted(metadata_root.rglob("run.json")):
        run_id = run_id_for_metadata(run_path, metadata_root)
        fit = run_path.parent
        run = read_json(run_path, {}) or {}
        status = read_json(fit / "status.json", {}) or {}
        history = read_json(fit / "history.json", []) or []
        summary = read_json(fit / "training_summary.json", {}) or {}
        config = run.get("config", {})
        model_config = config.get("model", {})
        training = config.get("training", {})
        plan = planned.get(run_id, {})
        phase = status.get("phase", "unknown")
        family = model_config.get("family") or plan.get("family")
        selection_metric = training.get("selection_metric", "macro_f1")
        best_epoch = ""
        if history:
            scored = [
                (entry.get("validation", {}).get(selection_metric), entry.get("epoch"))
                for entry in history
            ]
            scored = [(score, epoch) for score, epoch in scored if isinstance(score, (int, float))]
            if scored:
                best_epoch = max(scored)[1]
        event_count, event_bytes, tb_path = tensorboard_location_for(run_id, tensorboard_root)
        rows_by_id[run_id] = {
            "run_id": run_id,
            "scope": paper_scope(run_id),
            "planned": run_id in planned,
            "present": True,
            "paper_eligible": run_id in planned and phase == "completed",
            "phase": phase,
            "stop_reason": status.get("stop_reason") or summary.get("stop_reason") or "",
            "family": family or "",
            "model_name": plan.get("name") or infer_model_name(run_id, family),
            "seed": training.get("seed", plan.get("seed", status.get("seed", ""))),
            "sample_fps": plan.get("sample_fps", ""),
            "temporal_stride": plan.get("temporal_stride", ""),
            "parameters": run.get("model", {}).get("parameters", plan.get("parameters", "")),
            "state_bytes_batch1_fp32": plan.get("one_step_state_bytes_batch1_fp32", ""),
            "history_epochs": len(history),
            "epochs_completed": status.get("epochs_completed", summary.get("epochs_completed", len(history))),
            "epochs_requested": status.get("epochs_requested", training.get("epochs", "")),
            "best_epoch": best_epoch,
            "selection_metric": selection_metric,
            "best_validation_score": summary.get("best_validation_score", status.get("best_validation_score", "")),
            "batch_size": training.get("batch_size", run.get("batch_size", "")),
            "learning_rate": training.get("learning_rate", ""),
            "loss": training.get("loss", ""),
            "tensorboard_event_files": event_count,
            "tensorboard_event_bytes": event_bytes,
            "tensorboard_logdir": tb_path,
            "history_path": f"raw/run_metadata/runs/{run_id}/fit/history.json" if history else "",
            "model_config_json": json.dumps(model_config, sort_keys=True, separators=(",", ":")),
            "training_config_json": json.dumps(training, sort_keys=True, separators=(",", ":")),
        }

    for run_id, plan in planned.items():
        if run_id in rows_by_id:
            continue
        config = plan.get("config", {})
        training = config.get("training", {})
        model_config = config.get("model", {})
        event_count, event_bytes, tb_path = tensorboard_location_for(run_id, tensorboard_root)
        rows_by_id[run_id] = {
            "run_id": run_id,
            "scope": paper_scope(run_id),
            "planned": True,
            "present": False,
            "paper_eligible": False,
            "phase": "missing",
            "stop_reason": "not_started_or_no_run_metadata",
            "family": plan.get("family") or model_config.get("family", ""),
            "model_name": plan.get("name", ""),
            "seed": plan.get("seed", training.get("seed", "")),
            "sample_fps": plan.get("sample_fps", ""),
            "temporal_stride": plan.get("temporal_stride", ""),
            "parameters": plan.get("parameters", ""),
            "state_bytes_batch1_fp32": plan.get("one_step_state_bytes_batch1_fp32", ""),
            "history_epochs": 0,
            "epochs_completed": 0,
            "epochs_requested": training.get("epochs", ""),
            "best_epoch": "",
            "selection_metric": training.get("selection_metric", "macro_f1"),
            "best_validation_score": "",
            "batch_size": training.get("batch_size", ""),
            "learning_rate": training.get("learning_rate", ""),
            "loss": training.get("loss", ""),
            "tensorboard_event_files": event_count,
            "tensorboard_event_bytes": event_bytes,
            "tensorboard_logdir": tb_path,
            "history_path": "",
            "model_config_json": json.dumps(model_config, sort_keys=True, separators=(",", ":")),
            "training_config_json": json.dumps(training, sort_keys=True, separators=(",", ":")),
        }
    return [rows_by_id[key] for key in sorted(rows_by_id)]


def make_epoch_table(metadata_root: Path, run_rows: list[dict]) -> list[dict]:
    index = {row["run_id"]: row for row in run_rows}
    rows = []
    for history_path in sorted(metadata_root.rglob("history.json")):
        run_id = run_id_for_metadata(history_path, metadata_root)
        metadata = index.get(run_id, {})
        history = read_json(history_path, []) or []
        if not isinstance(history, list):
            continue
        for entry in history:
            if not isinstance(entry, dict):
                continue
            row = {
                "run_id": run_id,
                "scope": metadata.get("scope", paper_scope(run_id)),
                "paper_eligible": metadata.get("paper_eligible", False),
                "phase": metadata.get("phase", "unknown"),
                "family": metadata.get("family", ""),
                "model_name": metadata.get("model_name", ""),
                "seed": metadata.get("seed", ""),
            }
            row.update(scalar_leaves(entry))
            rows.append(row)
    return rows


def tensorboard_scope(log_dir: str) -> str:
    if log_dir.startswith("training/overnight_capacity/"):
        return "paper_sweep"
    if log_dir.startswith("research/"):
        return "legacy_or_diagnostic_research"
    return "manual_or_pilot_training"


def tensorboard_run_id(log_dir: str) -> str:
    prefix = "training/"
    if not log_dir.startswith(prefix):
        return ""
    value = log_dir[len(prefix):]
    if value.endswith("/progress"):
        value = value.removesuffix("/progress")
    return value if value.startswith("overnight_capacity/") else ""


def export_tensorboard(tensorboard_root: Path, include_progress: bool):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as error:
        raise RuntimeError(
            "TensorBoard is required to export scalar CSVs; run this with the project environment"
        ) from error

    directories = sorted({path.parent for path in tensorboard_root.rglob("events.out.tfevents.*")})
    log_rows = []
    scalar_rows = []
    for directory in directories:
        relative = directory.relative_to(tensorboard_root).as_posix()
        stream = "progress" if directory.name == "progress" else "main"
        files = sorted(directory.glob("events.out.tfevents.*"))
        tags = []
        points = 0
        first_wall_time = None
        last_wall_time = None
        error_text = ""
        try:
            accumulator = EventAccumulator(
                str(directory), size_guidance={"scalars": 0, "tensors": 0}
            )
            accumulator.Reload()
            tags = sorted(accumulator.Tags().get("scalars", []))
            for tag in tags:
                events = accumulator.Scalars(tag)
                points += len(events)
                for event in events:
                    first_wall_time = (
                        event.wall_time if first_wall_time is None
                        else min(first_wall_time, event.wall_time)
                    )
                    last_wall_time = (
                        event.wall_time if last_wall_time is None
                        else max(last_wall_time, event.wall_time)
                    )
                    if stream != "progress" or include_progress:
                        scalar_rows.append({
                            "scope": tensorboard_scope(relative),
                            "log_dir": relative,
                            "run_id": tensorboard_run_id(relative),
                            "stream": stream,
                            "tag": tag,
                            "step": event.step,
                            "wall_time_unix": format(event.wall_time, ".9f"),
                            "value": format(event.value, ".9g"),
                        })
        except Exception as error:  # Preserve raw events even if one legacy log is malformed.
            error_text = f"{type(error).__name__}: {error}"
        log_rows.append({
            "scope": tensorboard_scope(relative),
            "log_dir": relative,
            "run_id": tensorboard_run_id(relative),
            "stream": stream,
            "event_files": len(files),
            "event_bytes": sum(path.stat().st_size for path in files),
            "scalar_tags": ";".join(tags),
            "scalar_tag_count": len(tags),
            "scalar_points": points,
            "first_wall_time_unix": "" if first_wall_time is None else format(first_wall_time, ".9f"),
            "last_wall_time_unix": "" if last_wall_time is None else format(last_wall_time, ".9f"),
            "parse_error": error_text,
        })
    return log_rows, scalar_rows


def copy_inputs(project: Path, runs_root: Path, stage: Path) -> tuple[dict[str, str], dict]:
    source_by_relative = {}
    stats = Counter()
    tensorboard_sources = {
        "training": project / "artifacts/training/tensorboard",
        "research": project / "artifacts/research/tensorboard",
    }
    for label, root in tensorboard_sources.items():
        if not root.is_dir():
            continue
        for source in sorted(root.rglob("events.out.tfevents.*")):
            relative = Path("raw/tensorboard") / label / source.relative_to(root)
            stable_copy(source, stage / relative)
            source_by_relative[relative.as_posix()] = str(source.relative_to(project))
            stats["tensorboard_event_files"] += 1
            stats["tensorboard_event_bytes"] += source.stat().st_size

    for source in sorted(runs_root.rglob("*")):
        if not source.is_file():
            continue
        include = source.name in RUN_METADATA_NAMES
        if source.parent == runs_root / "overnight_capacity" and source.name in SWEEP_SUMMARY_NAMES:
            include = True
        if not include:
            continue
        relative = Path("raw/run_metadata/runs") / source.relative_to(runs_root)
        stable_copy(source, stage / relative)
        source_by_relative[relative.as_posix()] = f"runs/{source.relative_to(runs_root).as_posix()}"
        stats["run_metadata_files"] += 1
        stats["run_metadata_bytes"] += source.stat().st_size
    return source_by_relative, dict(stats)


def human_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def make_readme(summary: dict, include_progress: bool) -> str:
    partial = summary["partial_planned_runs"]
    missing = summary["missing_planned_runs"]
    return f"""# Training trajectory bundle

Snapshot created: `{summary['created_at']}`

This is a compact plotting and provenance package. It contains raw TensorBoard
event files and small run records, but no checkpoints, feature arrays, or
per-frame validation predictions.

## Paper sweep status at this snapshot

- Planned runs: {summary['planned_runs']}
- Complete and paper-eligible: {summary['complete_planned_runs']}
- Partial/incomplete: {len(partial)} ({', '.join(partial) if partial else 'none'})
- Missing/not started: {len(missing)} ({', '.join(missing) if missing else 'none'})

Only rows with `paper_eligible=true` in `tables/run_index.csv` and
`tables/epoch_metrics.csv` should be treated as completed paper-sweep runs.
Older calibration, pilot, manual, and diagnostic logs are retained for audit,
but are not automatically paper results.

## Ingredients

- `tables/run_index.csv`: one row per discovered run, plus every planned
  overnight run (including missing ones), with completion and provenance fields.
- `tables/epoch_metrics.csv`: wide, ready-to-plot epoch histories from
  `history.json`; validation columns include `validation.macro_f1`,
  `validation.accuracy`, `validation.edit`, and segmental F1 scores.
- `tables/tensorboard_scalars_long.csv`: long-form export from primary
  TensorBoard streams. These are per epoch for the overnight training runs;
  legacy extraction/diagnostic logs may use a different step unit. Progress
  streams are {'also exported' if include_progress else 'indexed but omitted from this CSV by default'}.
- `tables/tensorboard_log_index.csv`: every TensorBoard log directory, tag list,
  scalar count, byte count, time range, and parse status.
- `raw/tensorboard/`: all original TensorBoard event files. View them with
  `tensorboard --logdir raw/tensorboard/training` (or `raw/tensorboard/research`).
- `raw/run_metadata/`: histories, configs, lifecycle/status records, and compact
  training summaries copied from the mounted run store.
- `MANIFEST.json`: source mapping and SHA256 for every bundled file.

For paper plots, prefer `tables/epoch_metrics.csv`: it is stable, explicit, and
does not require TensorBoard. Keep the raw event files as the audit source and
for interactive inspection. Re-run `scripts/archive_training_trajectories.py`
after unfinished runs complete to produce a final snapshot.
"""


def manifest_records(stage: Path, source_by_relative: dict[str, str]) -> list[dict]:
    records = []
    for path in sorted(item for item in stage.rglob("*") if item.is_file()):
        relative = path.relative_to(stage).as_posix()
        if relative == "MANIFEST.json":
            continue
        records.append({
            "path": relative,
            "source": source_by_relative.get(relative),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return records


def write_archive(source: Path, destination: Path) -> dict:
    temporary = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True
        ) as archive:
            for path in sorted(item for item in source.rglob("*") if item.is_file()):
                archive.write(path, f"{source.name}/{path.relative_to(source).as_posix()}")
        with zipfile.ZipFile(temporary) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise RuntimeError(f"ZIP CRC verification failed for {bad}")
            members = len(archive.infolist())
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "members": members,
        "crc_verified": True,
    }


def collect(args) -> dict:
    project = args.project.resolve()
    runs_root = (args.runs_root or project / "runs").resolve()
    output = args.output.resolve()
    archive_path = (args.archive or output.with_suffix(".zip")).resolve()
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Run store is not available: {runs_root}")
    if output.exists() or archive_path.exists():
        if not args.force:
            raise FileExistsError(
                f"Output already exists ({output} or {archive_path}); pass --force to replace it"
            )
        if output.exists():
            shutil.rmtree(output)
        if archive_path.exists():
            archive_path.unlink()

    stage = output.with_name(f".{output.name}.tmp-{uuid.uuid4().hex}")
    try:
        source_by_relative, copied = copy_inputs(project, runs_root, stage)
        metadata_root = stage / "raw/run_metadata/runs"
        tensorboard_root = stage / "raw/tensorboard"
        run_rows = make_run_index(metadata_root, tensorboard_root)
        epoch_rows = make_epoch_table(metadata_root, run_rows)
        log_rows, scalar_rows = export_tensorboard(tensorboard_root, args.include_progress_scalars)

        write_csv(
            stage / "tables/run_index.csv",
            run_rows,
            ("run_id", "scope", "planned", "present", "paper_eligible", "phase",
             "stop_reason", "family", "model_name", "seed", "history_epochs"),
        )
        write_csv(
            stage / "tables/epoch_metrics.csv",
            epoch_rows,
            ("run_id", "scope", "paper_eligible", "phase", "family", "model_name",
             "seed", "epoch", "supervised_ce_per_frame", "train_supervised_loss_per_frame",
             "validation.macro_f1", "validation.accuracy", "validation.edit",
             "validation.segment_f1_10", "validation.segment_f1_25",
             "validation.segment_f1_50"),
        )
        write_csv(
            stage / "tables/tensorboard_log_index.csv",
            log_rows,
            ("scope", "log_dir", "run_id", "stream", "event_files", "event_bytes",
             "scalar_tag_count", "scalar_points", "parse_error"),
        )
        write_csv(
            stage / "tables/tensorboard_scalars_long.csv",
            scalar_rows,
            ("scope", "log_dir", "run_id", "stream", "tag", "step",
             "wall_time_unix", "value"),
        )

        planned = [row for row in run_rows if row["planned"]]
        complete = [row for row in planned if row["paper_eligible"]]
        partial = [row["run_id"] for row in planned if row["present"] and not row["paper_eligible"]]
        missing = [row["run_id"] for row in planned if not row["present"]]
        parse_errors = [row for row in log_rows if row["parse_error"]]
        summary = {
            "format_version": 1,
            "created_at": utc_now(),
            "project": str(project),
            "runs_source": str(runs_root),
            "planned_runs": len(planned),
            "complete_planned_runs": len(complete),
            "partial_planned_runs": partial,
            "missing_planned_runs": missing,
            "discovered_runs": len(run_rows),
            "history_epoch_rows": len(epoch_rows),
            "tensorboard_log_directories": len(log_rows),
            "tensorboard_scalar_rows": len(scalar_rows),
            "tensorboard_parse_errors": len(parse_errors),
            **copied,
        }
        readme_path = stage / "README.md"
        readme_path.write_text(make_readme(summary, args.include_progress_scalars))

        records = manifest_records(stage, source_by_relative)
        summary["bundled_files_excluding_manifest"] = len(records)
        summary["bundled_bytes_excluding_manifest"] = sum(row["bytes"] for row in records)
        manifest = {
            "summary": summary,
            "files": records,
            "notes": [
                "The manifest does not hash itself.",
                "Event files are stable snapshots; incomplete runs are explicitly flagged.",
                "Checkpoints and best_validation per-frame payloads are intentionally excluded.",
            ],
        }
        (stage / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        stage.replace(output)
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise

    archive = write_archive(output, archive_path)
    return {
        **summary,
        "output_directory": str(output),
        "output_size": human_bytes(sum(path.stat().st_size for path in output.rglob("*") if path.is_file())),
        "archive": archive,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--runs-root", type=Path, help="Mounted run store (default: PROJECT/runs)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive", type=Path, help="ZIP destination (default: OUTPUT.zip)")
    parser.add_argument(
        "--include-progress-scalars", action="store_true",
        help="Also expand high-frequency progress streams into the long CSV",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing output bundle")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        result = collect(args)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
