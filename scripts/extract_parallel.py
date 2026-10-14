#!/usr/bin/env python3
"""Extract independent videos with the existing CLI, then verify one shared feature cache."""
from __future__ import annotations

import argparse
import copy
import errno
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from poultry.common import digest, fingerprint, load_config, provenance, read_json, write_json
from poultry.data.store import (
    feature_content_hash, load_manifest, load_sequence, preparation_hash, save_manifest,
    verify_feature_contract,
)

PREPROCESS = "RGB; fixed bbox margin; direct bilinear antialiased resize; explicit normalization"


def weight_fingerprint(weights):
    """Exactly the FrozenEncoder fingerprint, without loading a model or touching CUDA."""
    weights = Path(weights)
    files = ([weights] if weights.is_file() else sorted(
        p for p in weights.rglob("*") if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(weights).parts)))
    if not files:
        raise FileNotFoundError(f"No local encoder weight files: {weights}")
    return fingerprint({str(p.relative_to(weights) if weights.is_dir() else p.name): digest(p)
                        for p in files})


def extraction_identity(prepared, encoder, weights_hash, raw_root, batch_size):
    """Match extract.py's identity exactly, including the original manifest bytes."""
    return fingerprint({
        "prepared_manifest_sha256": digest(Path(prepared) / "manifest.json"),
        "label_schema_sha256": digest(Path(prepared) / "label_schema.json"),
        "encoder": encoder, "weights": weights_hash, "batch_size": batch_size,
        "raw_root": str(Path(raw_root).resolve()),
    })


def common_contract(manifest, encoder, weights_hash, schema_hash):
    return {
        "encoder": encoder, "weights_sha256": weights_hash,
        "sample_fps": manifest["sample_fps"],
        "crop_margin": manifest["data_config"]["crop_margin"],
        "label_schema_sha256": schema_hash, "source_fingerprint": manifest["source_fingerprint"],
        "preprocess": PREPROCESS, "missing_crop_feature": "zero_vector", "dtype": "float32",
    }


def link_or_copy(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(source) != digest(target):
            raise ValueError(f"Existing target disagrees with source: {target}")
        return
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP}:
            raise
        shutil.copy2(source, target)


def _safe_relative(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe cache path: {relative}")
    return Path(root) / relative


def _metadata(manifest):
    return {k: v for k, v in manifest.items()
            if k not in {"sequences", "feature_contract", "extraction_provenance"}}


def validate_rows(cache, rows, expected, input_root, feature_dim):
    """Check every source row, checksum, alignment, frame count and missing-crop vector."""
    expected = {r["sequence_id"]: r for r in expected}
    ids = [r["sequence_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Feature part has duplicated/missing/unexpected sequence IDs")
    for row in rows:
        original = expected[row["sequence_id"]]
        if any(row.get(key) != value for key, value in original.items()):
            raise ValueError(f"Part changed source annotation metadata: {row['sequence_id']}")
        source = _safe_relative(input_root, original["sequence_file"])
        annotation = _safe_relative(cache, row["sequence_file"])
        features = _safe_relative(cache, row["feature_file"])
        if digest(source) != original["sequence_sha256"]:
            raise ValueError(f"Corrupt source annotations: {source}")
        if digest(annotation) != original["sequence_sha256"]:
            raise ValueError(f"Part annotation checksum differs from source: {annotation}")
        if digest(features) != row["feature_sha256"]:
            raise ValueError(f"Corrupt part feature file: {features}")
        arrays = load_sequence(cache, row, features=True)
        values = arrays["features"]
        if values.shape != (original["num_frames"], feature_dim) or values.dtype != np.float32:
            raise ValueError(f"Feature shape/dtype changed: {features}")
        if len(arrays["labels"]) != original["num_frames"]:
            raise ValueError(f"Frame/label count changed: {annotation}")
        if np.any(values[~arrays["crop_valid"].astype(bool)] != 0):
            raise ValueError(f"Invalid crop feature is not the frozen zero vector: {features}")


def initialize(prepared, output, encoder_path, weights, raw_root, batch_size=192):
    """Prepare deterministic per-video inputs. This function performs no GPU work."""
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    raw_root, weights = Path(raw_root).resolve(), Path(weights).resolve()
    manifest = load_manifest(prepared)
    if "feature_contract" in manifest:
        raise ValueError("Parallel extraction expects prepared annotations, not a feature cache")
    encoder = load_config(encoder_path)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    weights_hash = weight_fingerprint(weights)
    identity = extraction_identity(prepared, encoder, weights_hash, raw_root, batch_size)
    contract = {
        "identity": identity, "prepared": str(prepared), "raw_root": str(raw_root),
        "weights": str(weights), "weights_hash": weights_hash, "encoder": encoder,
        "batch_size": batch_size, "python": sys.executable,
        "prepared_manifest_sha256": digest(prepared / "manifest.json"),
        "schema_sha256": digest(prepared / "label_schema.json"),
        "filtering_sha256": digest(prepared / "filtering_report.json"),
        "source_code": {str(p): digest(p) for p in (
            Path(__file__).resolve().parents[1] / "src/poultry/feature_extraction/extract.py",
            Path(__file__).resolve().parents[1] / "src/poultry/feature_extraction/encoders.py",
            Path(__file__).resolve().parents[1] / "src/poultry/data/store.py",
            Path(__file__).resolve().parents[1] / "src/poultry/common.py",
            Path(__file__).resolve(),
        )},
    }
    state_path = output / "parallel_manifest.json"
    if state_path.exists():
        saved = read_json(state_path)
        if saved["contract"] != contract or saved["contract_hash"] != fingerprint(contract):
            raise ValueError("Parallel extraction frozen inputs/source changed")
        return saved
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Select a fresh parallel output directory")
    grouped = defaultdict(list)
    for row in manifest["sequences"]:
        stem = row["video_stem"]
        if Path(stem).name != stem or stem in {".", ".."}:
            raise ValueError("Unsafe video stem")
        grouped[stem].append(row)
        if digest(_safe_relative(prepared, row["sequence_file"])) != row["sequence_sha256"]:
            raise ValueError(f"Corrupt source annotations: {row['sequence_id']}")
    output.mkdir(parents=True, exist_ok=True)
    videos = []
    for stem, rows in sorted(grouped.items()):
        video_input = output / "prepared_parts" / stem
        video_input.mkdir(parents=True)
        part_manifest = copy.deepcopy(manifest)
        part_manifest["sequences"] = rows
        save_manifest(video_input, part_manifest)
        for name in ("label_schema.json", "filtering_report.json"):
            shutil.copy2(prepared / name, video_input / name)
        for row in rows:
            link_or_copy(_safe_relative(prepared, row["sequence_file"]),
                         _safe_relative(video_input, row["sequence_file"]))
        videos.append({"stem": stem, "prepared": str(video_input),
                       "output": str(output / "parts" / stem),
                       "observations": sum(r["num_frames"] for r in rows),
                       "identity": extraction_identity(video_input, encoder, weights_hash,
                                                       raw_root, batch_size),
                       "manifest_sha256": digest(video_input / "manifest.json")})
    resolved_encoder = output / "resolved_encoder.json"
    write_json(resolved_encoder, encoder)
    plan = {"format_version": 1, "contract": contract, "contract_hash": fingerprint(contract),
            "encoder_path": str(resolved_encoder), "videos": videos,
            "total_observations": sum(v["observations"] for v in videos),
            "videos_hash": fingerprint(videos), "created_at_unix": time.time()}
    write_json(state_path, plan)
    write_json(output / "parallel_status.json", {"videos": {}, "contract_hash": plan["contract_hash"]})
    return plan


def validate_plan(plan):
    contract = plan["contract"]
    if fingerprint(contract) != plan["contract_hash"] or fingerprint(plan["videos"]) != plan["videos_hash"]:
        raise ValueError("Parallel extraction manifest contract was altered")
    if sys.executable != contract["python"]:
        raise ValueError("Frozen extraction Python interpreter changed")
    prepared = Path(contract["prepared"])
    if (digest(prepared / "manifest.json") != contract["prepared_manifest_sha256"] or
            digest(prepared / "label_schema.json") != contract["schema_sha256"] or
            digest(prepared / "filtering_report.json") != contract["filtering_sha256"]):
        raise ValueError("Prepared extraction inputs changed")
    if weight_fingerprint(contract["weights"]) != contract["weights_hash"]:
        raise ValueError("Frozen encoder weights changed")
    if load_config(plan["encoder_path"]) != contract["encoder"]:
        raise ValueError("Frozen encoder configuration changed")
    for path, sha in contract["source_code"].items():
        if digest(path) != sha:
            raise ValueError(f"Frozen extraction source changed: {path}")
    for video in plan["videos"]:
        root = Path(video["prepared"])
        if (digest(root / "manifest.json") != video["manifest_sha256"] or
                extraction_identity(root, contract["encoder"], contract["weights_hash"],
                                    contract["raw_root"], contract["batch_size"]) != video["identity"]):
            raise ValueError(f"Frozen per-video prepared inputs changed: {video['stem']}")


def validate_part(plan, video, require_receipt=False):
    cache, prepared = Path(video["output"]), Path(video["prepared"])
    source = load_manifest(prepared)
    part = load_manifest(cache)
    contract = plan["contract"]
    if _metadata(part) != _metadata(source):
        raise ValueError("Part changed full source/split/filter metadata")
    actual = dict(part["feature_contract"])
    actual.pop("preparation_hash", None)
    actual.pop("feature_content_hash", None)
    expected = common_contract(source, contract["encoder"], contract["weights_hash"],
                               contract["schema_sha256"])
    if actual != expected:
        raise ValueError("Part encoder/dtype/preprocessing/label contract mismatch")
    verify_feature_contract(cache, part)
    if digest(cache / "label_schema.json") != contract["schema_sha256"]:
        raise ValueError("Part changed the full frozen label schema")
    if digest(cache / "filtering_report.json") != contract["filtering_sha256"]:
        raise ValueError("Part changed the full filtering report")
    state = read_json(cache / "extraction_state.json")
    if (state["identity"] != video["identity"] or state["status"] != "completed"
            or set(state["completed_videos"]) != {video["stem"]}
            or state["completed_videos"][video["stem"]] != part["sequences"]):
        raise ValueError("Per-video extraction completion state mismatch")
    validate_rows(cache, part["sequences"], source["sequences"], prepared,
                  contract["encoder"]["feature_dim"])
    receipt = {
        "contract_hash": plan["contract_hash"], "identity": video["identity"],
        "manifest_sha256": digest(cache / "manifest.json"),
        "state_sha256": digest(cache / "extraction_state.json"),
        "feature_contract_hash": fingerprint(part["feature_contract"]),
    }
    if require_receipt and read_json(cache / "complete_receipt.json") != receipt:
        raise ValueError("Per-video verified completion receipt mismatch")
    return part, receipt


def adopt_serial_completed(plan, serial_root):
    """Adopt only state-committed, checksummed videos from the exact serial run."""
    serial_root = Path(serial_root)
    state = read_json(serial_root / "extraction_state.json")
    contract = plan["contract"]
    if state["identity"] != contract["identity"]:
        raise ValueError("Serial source does not have the same full extraction identity")
    if digest(serial_root / "label_schema.json") != contract["schema_sha256"]:
        raise ValueError("Serial source changed the full frozen schema")
    if digest(serial_root / "filtering_report.json") != contract["filtering_sha256"]:
        raise ValueError("Serial source changed the filtering report")
    by_stem = {v["stem"]: v for v in plan["videos"]}
    if set(state["completed_videos"]) - set(by_stem):
        raise ValueError("Serial completion state includes unexpected videos")
    adopted = []
    for stem, rows in state["completed_videos"].items():
        video = by_stem[stem]
        cache = Path(video["output"])
        if (cache / "complete_receipt.json").is_file():
            validate_part(plan, video, require_receipt=True)
            continue
        if cache.exists() and any(cache.iterdir()):
            raise ValueError(f"Cannot seed over an existing partial worker: {stem}")
        source = load_manifest(video["prepared"])
        validate_rows(serial_root, rows, source["sequences"], video["prepared"],
                      contract["encoder"]["feature_dim"])
        cache.mkdir(parents=True, exist_ok=True)
        for name in ("label_schema.json", "filtering_report.json"):
            shutil.copy2(Path(video["prepared"]) / name, cache / name)
        for row in rows:
            for field in ("sequence_file", "feature_file"):
                link_or_copy(_safe_relative(serial_root, row[field]),
                             _safe_relative(cache, row[field]))
        part = copy.deepcopy(source)
        part["sequences"] = copy.deepcopy(rows)
        part["feature_contract"] = {
            **common_contract(part, contract["encoder"], contract["weights_hash"],
                              contract["schema_sha256"]),
            "preparation_hash": preparation_hash(part),
            "feature_content_hash": feature_content_hash(part),
        }
        part["extraction_provenance"] = {
            **provenance(contract["encoder"]), "adopted_serial_root": str(serial_root.resolve()),
            "adopted_serial_identity": state["identity"], "verified_at_unix": time.time(),
            "note": "Only state-committed video rows with verified source/feature SHA and alignment were adopted.",
        }
        save_manifest(cache, part)
        write_json(cache / "extraction_state.json", {
            "identity": video["identity"], "completed_videos": {stem: rows}, "status": "completed"})
        _, receipt = validate_part(plan, video)
        write_json(cache / "complete_receipt.json", receipt)
        adopted.append(stem)
    return adopted


def merge_parts(plan, output):
    """Restore the original complete sequence inventory and one full-cache contract."""
    output = Path(output)
    source = load_manifest(plan["contract"]["prepared"])
    entries, parts = {}, []
    for video in plan["videos"]:
        part, _ = validate_part(plan, video, require_receipt=True)
        parts.append(part)
        for row in part["sequences"]:
            if row["sequence_id"] in entries:
                raise ValueError("Duplicate sequence across video parts")
            entries[row["sequence_id"]] = (row, Path(video["output"]))
    if set(entries) != {r["sequence_id"] for r in source["sequences"]}:
        raise ValueError("Merged cache does not cover the complete prepared sequence inventory")
    rows = []
    for original in source["sequences"]:
        row, cache = entries[original["sequence_id"]]
        for field in ("sequence_file", "feature_file"):
            link_or_copy(_safe_relative(cache, row[field]), _safe_relative(output, row[field]))
        rows.append(row)
    for name in ("label_schema.json", "filtering_report.json"):
        shutil.copy2(Path(plan["contract"]["prepared"]) / name, output / name)
    merged = copy.deepcopy(source)
    merged["sequences"] = rows
    merged["raw_root"] = plan["contract"]["raw_root"]
    merged["feature_contract"] = {
        **common_contract(merged, plan["contract"]["encoder"], plan["contract"]["weights_hash"],
                          plan["contract"]["schema_sha256"]),
        "preparation_hash": preparation_hash(merged),
        "feature_content_hash": feature_content_hash(merged),
    }
    merged["extraction_provenance"] = {
        **provenance(plan["contract"]["encoder"]),
        "scope": "same-encoder independent-video CLI subprocesses, checksummed exact merge",
        "parallel_contract_hash": plan["contract_hash"],
        "part_manifests": [str(Path(v["output"]) / "manifest.json") for v in plan["videos"]],
        "part_provenance": [part.get("extraction_provenance") for part in parts],
    }
    validate_rows(output, rows, source["sequences"], plan["contract"]["prepared"],
                  plan["contract"]["encoder"]["feature_dim"])
    verify_feature_contract(output, merged)
    save_manifest(output, merged)
    write_json(output / "extraction_state.json", {
        "identity": plan["contract"]["identity"], "status": "completed",
        "completed_videos": {v["stem"]: [r for r in rows if r["video_stem"] == v["stem"]]
                             for v in plan["videos"]}})
    write_json(output / "merged_receipt.json", {
        "contract_hash": plan["contract_hash"], "manifest_sha256": digest(output / "manifest.json"),
        "feature_contract_hash": verify_feature_contract(output, merged),
        "videos": len(plan["videos"]), "sequences": len(rows),
        "observations": sum(r["num_frames"] for r in rows), "completed_at_unix": time.time(),
    })
    return merged


def run(plan, output, workers=4, device="cuda", tensorboard_dir=None):
    """Only the parent mutates central status; every worker has separate outputs and events."""
    if not 1 <= workers <= 16:
        raise ValueError("workers must be from 1 to 16")
    validate_plan(plan)
    output = Path(output)
    lock = output / "execution.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Parallel extraction lock exists; verify no driver/children run before removing it") from error
    os.write(fd, f"{os.getpid()}\n".encode())
    os.close(fd)
    active, complete, pending = {}, {}, []
    status_path = output / "parallel_status.json"
    status = read_json(status_path)
    started = time.monotonic()
    baseline_observations = 0
    writer = None
    last_error = None

    def aggregate(phase):
        verified = sum(v["observations"] for v in complete.values())
        observations = 0
        running = []
        for stem, (_, _, video, _, _) in active.items():
            snapshot = {}
            path = Path(video["output"]) / "status.json"
            if path.is_file():
                try:
                    snapshot = read_json(path)
                except (OSError, ValueError):
                    pass  # Worker telemetry is advisory; completion contracts are authoritative.
            current = min(video["observations"], max(0, snapshot.get("completed_observations", 0)))
            observations += current
            running.append({"video": stem, "observations_processed": current,
                            "video_observations": video["observations"], **snapshot})
        progress = {
            "phase": phase, "contract_hash": plan["contract_hash"], "workers": workers,
            "error": last_error,
            "completed_videos": len(complete), "total_videos": len(plan["videos"]),
            "active_videos": running, "videos_active": len(active),
            "verified_observations": verified, "inflight_observations_processed": observations,
            "completed_observations": verified + observations,
            "total_observations": plan["total_observations"],
            "fraction_complete": (verified + observations) / max(plan["total_observations"], 1),
            "session_seconds": time.monotonic() - started, "updated_at_unix": time.time(),
            "session_observations_processed": max(0, verified + observations - baseline_observations),
            "observations_per_second": max(0, verified + observations - baseline_observations)
                / max(time.monotonic() - started, 1e-9),
            "videos_pending": len(pending),
        }
        write_json(output / "global_progress.json", progress)
        write_json(output / "status.json", progress)
        write_json(status_path, status)
        if writer:
            step = verified + observations
            for key in ("completed_videos", "videos_active", "verified_observations",
                        "completed_observations", "fraction_complete", "observations_per_second"):
                writer.add_scalar("extraction_parallel/" + key, progress[key], step)
            writer.flush()
        return progress

    try:
        for video in plan["videos"]:
            if (Path(video["output"]) / "complete_receipt.json").is_file():
                validate_part(plan, video, require_receipt=True)
                complete[video["stem"]] = video
                status["videos"].setdefault(video["stem"], {}).update(state="verified_complete")
            else:
                pending.append(video)
        baseline_observations = sum(v["observations"] for v in complete.values())
        central = tensorboard_dir or os.environ.get("POULTRY_TENSORBOARD_DIR")
        if central:
            from torch.utils.tensorboard import SummaryWriter
            step = sum(v["observations"] for v in complete.values())
            writer = SummaryWriter(str(Path(central) / "_feature_extraction_parallel"),
                                   flush_secs=5, purge_step=step)
        aggregate("running")
        while pending or active:
            while pending and len(active) < workers:
                video = pending.pop(0)
                stem, cache = video["stem"], Path(video["output"])
                command = [sys.executable, "-u", "-m", "poultry", "extract",
                           "--data", video["prepared"], "--encoder", plan["encoder_path"],
                           "--weights", plan["contract"]["weights"],
                           "--raw-root", plan["contract"]["raw_root"], "--output", str(cache),
                           "--batch-size", str(plan["contract"]["batch_size"]), "--device", device]
                if cache.exists() and any(cache.iterdir()):
                    saved_state = cache / "extraction_state.json"
                    if saved_state.is_file():
                        if read_json(saved_state)["identity"] != video["identity"]:
                            raise ValueError(f"Partial worker identity changed: {stem}")
                        command.append("--resume")
                    else:
                        quarantine = output / "quarantine" / f"{stem}_{time.time_ns()}"
                        quarantine.parent.mkdir(exist_ok=True)
                        cache.rename(quarantine)
                previous = status["videos"].get(stem, {})
                attempt = len(previous.get("attempts", [])) + 1
                log = output / "logs" / f"{stem}_attempt{attempt}.log"
                log.parent.mkdir(exist_ok=True)
                handle = log.open("w")
                handle.write(shlex.join(command) + "\n")
                handle.flush()
                env = os.environ.copy()
                env.setdefault("OMP_NUM_THREADS", "1")
                env.setdefault("MKL_NUM_THREADS", "1")
                if central:
                    env["POULTRY_TENSORBOARD_DIR"] = str(Path(central) / "workers" / stem)
                record = {"attempt": attempt, "command": command, "log": str(log),
                          "started_at_unix": time.time(), "state": "running"}
                status["videos"][stem] = {"state": "running",
                                            "attempts": previous.get("attempts", []) + [record]}
                print(f"Extracting {stem}; log={log}", flush=True)
                try:
                    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env)
                except BaseException as error:
                    handle.close()
                    record.update(state="failed", error=f"{type(error).__name__}: {error}")
                    status["videos"][stem]["state"] = "failed"
                    raise
                active[stem] = (process, handle, video, record, time.monotonic())
                aggregate("running")
            for stem, (process, handle, video, record, start) in list(active.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                handle.close()
                if returncode:
                    record.update(state="failed", returncode=returncode,
                                  elapsed_seconds=time.monotonic() - start)
                    status["videos"][stem]["state"] = "failed"
                    raise subprocess.CalledProcessError(returncode, record["command"])
                _, receipt = validate_part(plan, video)
                write_json(Path(video["output"]) / "complete_receipt.json", receipt)
                record.update(state="verified_complete", elapsed_seconds=time.monotonic() - start,
                              ended_at_unix=time.time())
                status["videos"][stem]["state"] = "verified_complete"
                complete[stem] = video
                del active[stem]
                aggregate("running")
            aggregate("running")
            if active:
                time.sleep(2)
        aggregate("verifying_merge")
        merged = merge_parts(plan, output)
        aggregate("completed")
        return {"videos": len(complete), "sequences": len(merged["sequences"]),
                "observations": plan["total_observations"], "manifest": str(output / "manifest.json")}
    except BaseException as error:
        last_error = f"{type(error).__name__}: {error}"
        for process, _, _, _, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for stem, (process, handle, _, record, start) in active.items():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            handle.close()
            record.update(state="failed", error=f"{type(error).__name__}: {error}",
                          elapsed_seconds=time.monotonic() - start)
            status["videos"][stem]["state"] = "failed"
        active.clear()
        aggregate("failed")
        raise
    finally:
        if writer:
            writer.close()
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tensorboard-dir")
    parser.add_argument("--seed-from", help="Adopt verified state-committed videos from an identical serial extraction")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze inputs and seed completed videos without starting GPU workers")
    args = parser.parse_args()
    plan = initialize(args.data, args.output, args.encoder, args.weights, args.raw_root, args.batch_size)
    validate_plan(plan)
    if args.seed_from:
        adopted = adopt_serial_completed(plan, args.seed_from)
        print(f"Adopted {len(adopted)} verified completed videos", flush=True)
    if args.prepare_only:
        print(f"Prepared {len(plan['videos'])} video workers; no GPU subprocesses started", flush=True)
    else:
        result = run(plan, Path(args.output).resolve(), args.workers, args.device, args.tensorboard_dir)
        print(result, flush=True)


if __name__ == "__main__":
    main()
