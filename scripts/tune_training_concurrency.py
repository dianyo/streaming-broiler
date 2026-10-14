#!/usr/bin/env python3
"""Bounded real-training throughput diagnostic; never evaluates test data or changes research configs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TEMPORAL = ("tcn", "transformer", "mamba2", "gated_delta")
RUN_COUNTS = {"frame": 9, "tcn": 12, "transformer": 12, "mamba2": 18, "gated_delta": 18}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def gpu_sample(index):
    output = subprocess.run([
        "nvidia-smi", f"--id={index}",
        "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
    row = next(csv.reader(output.stdout.splitlines(), skipinitialspace=True))
    result = {"timestamp": time.time(), "monotonic": time.monotonic(), "index": int(row[0]), "uuid": row[1]}
    for name, value in zip(("utilization_percent", "memory_used_mib", "memory_total_mib", "power_watts"), row[2:]):
        try:
            number = float(value)
        except ValueError:
            continue
        if math.isfinite(number):
            result[name] = number
    return result


def process_memory(processes, cpu_totals):
    rss = cpu_peak = tree_rss = 0
    roots = {process.pid for process, *_ in processes if process.poll() is None}
    pending, seen = list(roots), set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            values = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                      for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":" in line}
            current_rss = int(values.get("VmRSS", "0 kB").split()[0]) * 1024
            tree_rss += current_rss
            if pid in roots:
                rss += current_rss
                cpu_peak += int(values.get("VmHWM", "0 kB").split()[0]) * 1024
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            cpu_totals[(pid, fields[19])] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
            pending.extend(int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            pass
    return {"aggregate_worker_rss_bytes": rss, "sum_worker_rss_high_water_bytes": cpu_peak,
            "aggregate_owned_process_tree_rss_bytes": tree_rss,
            "aggregate_owned_process_cpu_seconds": sum(cpu_totals.values())}


def worker(job_path, barrier, device):
    startup = time.perf_counter()
    job = read(job_path)
    status_path = Path(job["directory"]) / "status.json"
    result_path = Path(job["directory"]) / "result.json"
    try:
        os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import resource
        import numpy as np
        import torch
        sys.path.insert(0, str(PROJECT / "src"))
        from poultry.common import IGNORE, seed_all, tree_map
        from poultry.data.store import load_sequence
        from poultry.models.temporal import build_model
        from poultry.training.train import loss_sum

        torch.set_num_threads(1)
        config, spec = job["config"], job["config"]["training"]
        seed_all(spec["seed"])
        chosen_device = torch.device(device)
        if chosen_device.type != "cuda":
            raise ValueError("This diagnostic measures actual CUDA training, not CPU reference kernels")
        if spec.get("amp", False) and not torch.cuda.is_bf16_supported():
            raise ValueError("Actual configured BF16 training AMP is unavailable")
        schema = read(Path(job["features"]) / "label_schema.json")
        model = build_model(config["model"], job["input_dim"], len(schema["actions"]),
                            len(schema["postures"]) if spec.get("posture_weight", 0) else 0).to(device).train()
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if parameter.ndim < 2 or getattr(parameter, "_no_weight_decay", False) else decay).append(parameter)
        optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0}],
                                      lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
        # Match the first production epoch's warmup learning rate, without changing AdamW or batch size.
        factor = min(1.0, 1 / spec["warmup_epochs"]) if spec.get("warmup_epochs", 0) else 1.0
        for group in optimizer.param_groups:
            group["lr"] = spec["learning_rate"] * factor
        if spec.get("loss", "ce") != "ce":
            raise ValueError("Core throughput diagnostic requires the actual primary CE configuration")
        arrays = [load_sequence(job["features"], row, features=True) for row in job["sequences"]]
        torch.cuda.synchronize(device)
        startup_seconds = time.perf_counter() - startup
        write(status_path, {"phase": "warming", "pid": os.getpid(), "startup_seconds": startup_seconds})

        def sequence(index):
            data = arrays[index % len(arrays)]
            state = None
            supervised = int((data["labels"] != IGNORE).sum())
            posture_count = int((data["posture_labels"] != IGNORE).sum())
            optimizer.zero_grad(set_to_none=True)
            chunks = 0
            for start in range(0, len(data["labels"]), spec["chunk_steps"]):
                end = start + spec["chunk_steps"]
                x = torch.tensor(np.array(data["features"][start:end], copy=True), device=device)[None]
                y = torch.tensor(data["labels"][start:end], device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=spec.get("amp", False)):
                    result, state = model(x, state, return_state=True)
                    loss = loss_sum(result["actions"][0], y) / max(1, supervised)
                    if model.posture_head is not None and posture_count:
                        posture = torch.tensor(data["posture_labels"][start:end], device=device)
                        loss = loss + spec["posture_weight"] * loss_sum(result["postures"][0], posture) / posture_count
                if not torch.isfinite(loss):
                    raise FloatingPointError("Diagnostic training loss is nonfinite")
                loss.backward()
                # Match production's host scalar materialization and detached carried state.
                float(loss.detach())
                state = tree_map(lambda tensor: tensor.detach(), state)
                chunks += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.get("grad_clip", 1.0), error_if_nonfinite=True)
            optimizer.step()  # One update after the full real sequence, never per chunk.
            return chunks, len(data["labels"])

        warm_started = time.perf_counter()
        warm_chunks = 0
        for index in range(job["warm_sequences"]):
            warm_chunks += sequence(index)[0]
        torch.cuda.synchronize(device)
        warm_seconds = time.perf_counter() - warm_started
        write(status_path, {"phase": "ready", "pid": os.getpid(), "startup_seconds": startup_seconds,
                            "warmup_seconds": warm_seconds, "warmup_chunks": warm_chunks})
        wait_started = time.monotonic()
        while not Path(barrier).is_file():
            if time.monotonic() - wait_started > job["timeout_seconds"]:
                raise TimeoutError("Controller did not release warmup barrier")
            time.sleep(0.05)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        chunks = frames = completed = 0
        for index in range(job["measure_sequences"]):
            count, frame_count = sequence(index)
            chunks += count
            frames += frame_count
            completed += 1
        torch.cuda.synchronize(device)
        ended = time.monotonic()
        result = {"family": model.family, "replica": job["replica"], "pid": os.getpid(),
                  "startup_seconds": startup_seconds, "warmup_seconds": warm_seconds,
                  "warmup_chunks": warm_chunks, "barrier_wait_seconds": started - wait_started,
                  "measurement_started_monotonic": started, "measurement_ended_monotonic": ended,
                  "measurement_seconds": ended - started, "chunks": chunks, "frames": frames,
                  "optimizer_updates": completed, "chunks_per_second": chunks / (ended - started),
                  "frames_per_second": frames / (ended - started),
                  "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
                  "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "model": model.description(), "training": spec, "status": "completed"}
        write(result_path, result)
        write(status_path, {"phase": "completed", "pid": os.getpid()})
    except BaseException as error:
        write(result_path, {"status": "failed", "family": job["config"]["model"]["family"],
                            "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                            "oom": "out of memory" in str(error).lower()})
        raise


def terminate_owned(processes):
    for process, *_ in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 5
    for process, handle, *_ in processes:
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        handle.close()


def run_candidate(directory, jobs, args):
    processes, samples, cpu_totals = [], [], {}
    barrier = directory / "measurement_start.json"
    started = time.monotonic()
    released = None
    failure = None
    previous_handlers = {}
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Controller received signal {signum}")
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, interrupted)
    try:
        for job in jobs:
            path = Path(job["directory"]) / "job.json"
            write(path, job)
            handle = (path.parent / "worker.log").open("w")
            environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1", "POULTRY_TENSORBOARD_DIR": ""}
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(path),
                                        "--barrier", str(barrier), "--device", args.device],
                                       stdout=handle, stderr=subprocess.STDOUT, env=environment,
                                       cwd=PROJECT, start_new_session=True)
            processes.append((process, handle, path.parent))
        while True:
            snapshot = gpu_sample(args.gpu_index)
            snapshot.update(process_memory(processes, cpu_totals), phase="measurement" if released else "startup_warmup")
            previous_cpu = samples[-1]["aggregate_owned_process_cpu_seconds"] if samples else 0
            previous_time = samples[-1]["monotonic"] if samples else started
            snapshot["aggregate_owned_process_cpu_percent"] = (
                100 * (snapshot["aggregate_owned_process_cpu_seconds"] - previous_cpu)
                / max(1e-9, snapshot["monotonic"] - previous_time))
            samples.append(snapshot)
            with (directory / "samples.jsonl").open("a") as stream:
                stream.write(json.dumps(snapshot, allow_nan=False) + "\n")
            if (snapshot["memory_used_mib"] > args.max_gpu_used_mib
                    or snapshot["memory_total_mib"] - snapshot["memory_used_mib"] < args.min_gpu_headroom_mib):
                raise RuntimeError("GPU memory headroom limit reached; owned diagnostic jobs stopped")
            if snapshot["aggregate_owned_process_tree_rss_bytes"] > args.max_cpu_rss_gib * 1024**3:
                raise RuntimeError("Aggregate worker RSS limit reached")
            if time.monotonic() - started > args.timeout:
                raise TimeoutError("Bounded candidate exceeded timeout")
            for process, _handle, folder in processes:
                if process.poll() not in (None, 0):
                    detail = read(folder / "result.json") if (folder / "result.json").is_file() else {}
                    raise RuntimeError(f"Worker failed: {detail.get('error', process.returncode)}")
            if released is None and all((folder / "status.json").is_file()
                    and read(folder / "status.json")["phase"] == "ready" for _, _, folder in processes):
                released = time.monotonic()
                write(barrier, {"released_monotonic": released})
                print(f"{directory.name}: warmed {len(jobs)} jobs; measuring", flush=True)
            if all(process.poll() == 0 for process, *_ in processes):
                break
            time.sleep(args.sample_interval)
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        terminate_owned(processes)
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    result = {"workers": len(jobs), "status": "failed" if failure else "completed", "failure": failure,
              "controller_wall_seconds": time.monotonic() - started,
              "startup_and_warmup_wall_seconds": released - started if released else None,
              "peak_board_memory_used_mib": max((row["memory_used_mib"] for row in samples), default=None),
              "peak_aggregate_worker_rss_bytes": max((row["aggregate_worker_rss_bytes"] for row in samples), default=None),
              "peak_owned_process_tree_rss_bytes": max((row["aggregate_owned_process_tree_rss_bytes"] for row in samples), default=None),
              "peak_owned_process_cpu_percent": max((row["aggregate_owned_process_cpu_percent"] for row in samples), default=None),
              "cpu_percent_policy": "100 percent denotes one CPU core; includes observed owned compiler child processes",
              "jobs": [read(folder / "result.json") for _, _, folder in processes if (folder / "result.json").is_file()]}
    if not failure:
        ended = max(row["measurement_ended_monotonic"] for row in result["jobs"])
        elapsed = ended - released
        measured_samples = [row for row in samples if released <= row["monotonic"] <= ended]
        total_chunks = sum(row["chunks"] for row in result["jobs"])
        result.update(measurement_wall_seconds=elapsed, aggregate_chunks_per_second=total_chunks / elapsed,
                      aggregate_frames_per_second=sum(row["frames"] for row in result["jobs"]) / elapsed,
                      mean_measurement_gpu_utilization_percent=(sum(row["utilization_percent"] for row in measured_samples)
                          / len(measured_samples)) if measured_samples else None,
                      peak_measurement_board_memory_used_mib=max((row["memory_used_mib"] for row in measured_samples), default=None))
    write(directory / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=PROJECT / "runs/calibration/features")
    parser.add_argument("--spec", type=Path, default=PROJECT / "configs/experiments/research_core.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--skip-frame-baseline", action="store_true",
                        help="Reuse the separately recorded frame baseline for a fresh extension trial")
    parser.add_argument("--candidate-reason", default="Initial bounded 4/8/12 throughput comparison",
                        help="Record the prespecified reason for any additional candidate")
    parser.add_argument("--chunks-per-job", type=int, default=64)
    parser.add_argument("--warm-sequences", type=int, default=2)
    parser.add_argument("--max-total-chunks-per-job", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--max-gpu-used-mib", type=float, default=35 * 1024)
    parser.add_argument("--min-gpu-headroom-mib", type=float, default=4 * 1024)
    parser.add_argument("--max-cpu-rss-gib", type=float, default=22)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--barrier", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.barrier, args.device)
        return
    if args.output is None:
        parser.error("--output is required")
    if any(value not in (4, 8, 12, 16) for value in args.workers) or len(set(args.workers)) != len(args.workers):
        parser.error("Choose distinct --workers from 4 8 12 16 for an equal temporal-family mix")
    if not 1 <= args.chunks_per_job <= 128 or not 1 <= args.warm_sequences <= 4:
        parser.error("Bound chunks-per-job to 1–128 and warm-sequences to 1–4")
    if not 0.25 <= args.sample_interval <= 5 or not 0 < args.timeout <= 1800:
        parser.error("Require bounded sampling interval and timeout")
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.max_gpu_used_mib, args.min_gpu_headroom_mib, args.max_cpu_rss_gib)):
        parser.error("Memory limits must be finite and positive")
    if args.output.exists():
        raise FileExistsError("Select a fresh diagnostic output directory")
    sys.path.insert(0, str(PROJECT / "src"))
    from poultry.common import IGNORE, load_config, merge
    from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
    features = args.features.resolve()
    manifest = load_manifest(features)
    contract_hash = verify_feature_contract(features, manifest)
    spec = load_config(args.spec)
    configs = {name: merge(load_config(PROJECT / path), {"training": spec.get("training", {})})
               for name, path in spec["models"].items()}
    if set(configs) != {"frame", *TEMPORAL}:
        raise ValueError("Diagnostic requires all five actual primary model configs")
    if any(config["training"].get("mode", "stateful") != "stateful"
           or config["training"].get("batch_size", 1) != 1
           or config["training"]["chunk_steps"] != 256 for config in configs.values()):
        raise ValueError("Preserve actual stateful batch=1/chunk=256 protocol")
    # Complete longest train sequences of <=16 chunks preserve boundaries/normalization;
    # identical warmup shapes include the genuine final short chunk, with no padding or truncation.
    choices = sorted((row for row in manifest["sequences"] if row["split"] == "train"
                      and 256 <= row["num_frames"] <= 4096),
                     key=lambda row: (-row["num_frames"], row["sequence_id"]))
    if not choices:
        raise ValueError("Need a complete real training sequence of 256–4096 observations")
    row = choices[0]
    sequence_chunks = math.ceil(row["num_frames"] / 256)
    measure_sequences = math.ceil(args.chunks_per_job / sequence_chunks)
    actual_chunks = measure_sequences * sequence_chunks
    if actual_chunks + args.warm_sequences * sequence_chunks > args.max_total_chunks_per_job:
        raise ValueError("Warmup plus complete-sequence measurement exceeds the hard chunk budget")
    for name, hash_name in (("feature_file", "feature_sha256"), ("sequence_file", "sequence_sha256")):
        if sha(features / row[name]) != row[hash_name]:
            raise ValueError("Real calibration input hash mismatch")
    supervised_frames = int((load_sequence(features, row)["labels"] != IGNORE).sum())
    if supervised_frames == 0:
        raise ValueError("Diagnostic sequence needs real supervised training targets")
    args.output.mkdir(parents=True)
    def jobs_for(label, families):
        jobs = []
        for index, family in enumerate(families):
            config = json.loads(json.dumps(configs[family]))
            replica = index // 4 if family != "frame" else 0
            config["training"]["seed"] = replica
            jobs.append({"directory": str(args.output.resolve() / label / f"{family}_{replica}"),
                         "features": str(features), "sequences": [row], "config": config,
                         "input_dim": manifest["feature_contract"]["encoder"]["feature_dim"],
                         "replica": replica, "warm_sequences": args.warm_sequences,
                         "measure_sequences": measure_sequences, "timeout_seconds": args.timeout})
        return jobs
    plan = {"purpose": "Resource-only real train split diagnostic; no test targets or accuracy tuning",
            "script_sha256": sha(__file__), "features_manifest_sha256": sha(features / "manifest.json"),
            "feature_contract_hash": contract_hash, "feature_contract": manifest["feature_contract"],
            "selected_sequence": row, "selected_supervised_frames": supervised_frames,
            "configs": configs, "planned_training_runs_by_family": RUN_COUNTS,
            "requested_chunks_per_job": args.chunks_per_job, "actual_chunks_per_job": actual_chunks,
            "warmup_chunks_per_job": args.warm_sequences * sequence_chunks,
            "full_chunk_length": 256, "genuine_final_chunk_length": row["num_frames"] % 256 or 256,
            "workload": "Complete longest eligible real train sequence, repeated; reset only at sequence boundary; one AdamW update per full sequence; production loss normalization/detach/clip/AMP",
            "candidate_mix": "Equal four temporal families per four workers; frame measured separately; 60/69 planned runs temporal",
            "limits": vars(args) | {"features": str(features), "spec": str(args.spec), "output": str(args.output), "worker": None, "barrier": None}}
    write(args.output / "plan.json", plan)
    if args.dry_run:
        print(json.dumps({"plan": str(args.output / "plan.json"), "actual_chunks_per_job": actual_chunks,
                          "warmup_chunks_per_job": args.warm_sequences * sequence_chunks}))
        return
    results = []
    candidates = ([] if args.skip_frame_baseline else [("frame_baseline", ["frame"])])
    candidates += [(f"workers_{count}", list(TEMPORAL) * (count // 4)) for count in args.workers]
    for label, families in candidates:
        directory = args.output / label
        directory.mkdir()
        print(f"Starting {label}, {len(families)} jobs", flush=True)
        result = run_candidate(directory, jobs_for(label, families), args)
        results.append(result | {"candidate": label})
        write(args.output / "results.json", {"plan_sha256": sha(args.output / "plan.json"), "measurements": results})
        if result["status"] != "completed":
            # Higher worker counts are not attempted after OOM, headroom or worker failure.
            break
    valid = [row for row in results if row["status"] == "completed" and row["candidate"] != "frame_baseline"]
    fastest = max(valid, key=lambda row: row["aggregate_chunks_per_second"], default=None)
    # Prefer fewer workers when aggregate throughput is within 3% of the measured maximum.
    chosen = min((row for row in valid if row["aggregate_chunks_per_second"] >= 0.97 * fastest["aggregate_chunks_per_second"]),
                 key=lambda row: row["workers"], default=None) if fastest else None
    summary = {"plan_sha256": sha(args.output / "plan.json"), "measurements": results,
               "recommended_workers": chosen["workers"] if chosen else None,
               "selection": "Smallest memory-safe candidate within 3% of maximum measured aggregate chunks/s; VRAM occupancy is not a throughput proxy",
               "scope": "Warmed training-only resource diagnostic; no validation, checkpoint I/O, extraction, test accuracy, or Jetson measurements; not an end-to-end 69-run wall-time projection",
               "complete": len(results) == len(candidates) and all(row["status"] == "completed" for row in results)}
    write(args.output / "summary.json", summary)
    print(json.dumps({"summary": str(args.output / "summary.json"), "recommended_workers": summary["recommended_workers"]}))
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
