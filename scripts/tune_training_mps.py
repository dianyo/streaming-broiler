#!/usr/bin/env python3
"""One isolated, parity-gated 16-client MPS diagnostic; no scientific source/config changes."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("training_concurrency", PROJECT / "scripts/tune_training_concurrency.py")
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)
DOCS = "https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html#client-early-termination"


def pid_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"start_ticks": fields[19], "state": fields[0]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(pid, original):
    current = pid_identity(pid)
    return bool(current and original and current["start_ticks"] == original["start_ticks"] and current["state"] != "Z")


class MPS:
    def __init__(self, output, control, gpu_index):
        self.output, self.control = output, control
        self.private = Path(tempfile.mkdtemp(prefix="poultry-mps-", dir="/tmp"))
        self.pipe, self.logs = self.private / "pipe", self.private / "logs"
        self.pipe.mkdir(mode=0o700)
        self.logs.mkdir(mode=0o700)
        self.client_env = dict(os.environ)
        for key in list(self.client_env):
            if key.startswith("CUDA_MPS_") or key == "CUDA_VISIBLE_DEVICES":
                self.client_env.pop(key)
        self.client_env.update(CUDA_MPS_PIPE_DIRECTORY=str(self.pipe), CUDA_MPS_LOG_DIRECTORY=str(self.logs),
                               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.client_env["PYTHONPATH"] = str(PROJECT / "src") + (
            os.pathsep + self.client_env["PYTHONPATH"] if self.client_env.get("PYTHONPATH") else "")
        self.daemon_env = self.client_env | {"CUDA_VISIBLE_DEVICES": str(gpu_index)}
        self.owned_service = {}
        self.daemon_pid = None
        self.last_snapshot = 0.0
        self.max_clients = 0
        self.stopped = False
        self.cleanup_errors = []

    def command(self, command, timeout=10, require_success=True):
        record = {"timestamp": time.time(), "command": command}
        try:
            result = subprocess.run([self.control], input=command + "\n", env=self.client_env,
                                    capture_output=True, text=True, timeout=timeout)
            record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        except BaseException as error:
            record["error"] = f"{type(error).__name__}: {error}"
            self.append("control_commands.jsonl", record)
            raise
        self.append("control_commands.jsonl", record)
        if require_success and (result.returncode != 0 or re.search(r"\b(error|failed|invalid)\b", result.stdout, re.I)):
            raise RuntimeError(f"MPS command failed: {command}: {result.stdout} {result.stderr}")
        return result

    def append(self, name, value):
        with (self.output / name).open("a") as stream:
            stream.write(json.dumps(value, allow_nan=False) + "\n")

    @staticmethod
    def pids(text):
        return [int(value) for value in text.split() if re.fullmatch(r"[0-9]+", value)]

    def snapshot(self, force=False):
        if self.stopped:
            return {"servers": {}}
        if not force and time.monotonic() - self.last_snapshot < 1.0:
            return None
        self.last_snapshot = time.monotonic()
        servers = {}
        for pid in self.pids(self.command("get_server_list").stdout):
            self.owned_service.setdefault(pid, pid_identity(pid))
            servers[pid] = self.pids(self.command(f"get_client_list {pid}").stdout)
        result = {"timestamp": time.time(), "servers": servers, "ps": self.command("ps").stdout}
        self.max_clients = max(self.max_clients, sum(len(clients) for clients in servers.values()))
        self.append("mps_clients.jsonl", result)
        return result

    def start(self):
        completed = subprocess.run([self.control, "-d"], env=self.daemon_env,
                                   capture_output=True, text=True, timeout=10)
        self.append("control_commands.jsonl", {"timestamp": time.time(), "command": "-d",
                    "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr})
        completed.check_returncode()
        pid_file = self.pipe / "nvidia-cuda-mps-control.pid"
        deadline = time.monotonic() + 5
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.daemon_pid = int(pid_file.read_text().strip())
        self.owned_service[self.daemon_pid] = pid_identity(self.daemon_pid)
        percentage = self.command("get_default_active_thread_percentage").stdout.strip()
        if float(percentage) != 100.0:
            raise RuntimeError(f"Unexpected MPS thread partition: {percentage}; no override authorized")
        self.snapshot(force=True)

    def shutdown(self):
        if self.stopped:
            return
        # Installed NVIDIA manpage documents synchronous quit -t, including forced-server cleanup.
        # No client receives OS signals until this returns and all owned service PIDs are gone.
        try:
            self.snapshot(force=True)
        except BaseException as error:
            self.cleanup_errors.append(f"Final snapshot: {error}")
        try:
            self.command("quit -t 5", timeout=15, require_success=False)
        except BaseException as error:
            self.cleanup_errors.append(f"quit: {error}")
        deadline = time.monotonic() + 5
        while any(alive(pid, identity) for pid, identity in self.owned_service.items()) and time.monotonic() < deadline:
            time.sleep(0.1)
        remaining = [pid for pid, identity in self.owned_service.items() if alive(pid, identity)]
        proof = {"timestamp": time.time(), "daemon_pid": self.daemon_pid,
                 "owned_service_pid_identities": self.owned_service, "remaining_owned_service_pids": remaining,
                 "service_stopped": not remaining, "cleanup_errors": self.cleanup_errors}
        BENCH.write(self.output / "teardown.json", proof)
        if remaining:
            raise RuntimeError(f"MPS teardown incomplete; do not resume GPU work: {remaining}")
        self.stopped = True

    def terminate_owned(self, processes):
        live_processes = [process for process, *_ in processes if process.poll() is None]
        if live_processes and not self.stopped:
            try:
                snapshot = self.snapshot(force=True)
                clients = {client: server for server, members in snapshot["servers"].items() for client in members}
                for process in live_processes:
                    if process.pid not in clients:
                        # A starting client may connect between enumeration and OS termination.
                        raise RuntimeError(f"Live worker {process.pid} has no confirmed MPS registration")
                    result = self.command(f"terminate_client {clients[process.pid]} {process.pid}")
                    if result.stdout.strip() != "0":
                        raise RuntimeError(f"MPS did not acknowledge CUDA_SUCCESS for client {process.pid}")
            except BaseException as error:
                self.cleanup_errors.append(f"Client termination required entire service shutdown: {error}")
                self.shutdown()  # Verify server/context destruction before the first OS client signal.
        BENCH_ORIGINAL_TERMINATE(processes)


BENCH_ORIGINAL_TERMINATE = BENCH.terminate_owned


def run_probe(manager, args, output, baseline=None, report=None, mps=False):
    command = [sys.executable, str(args.probe_script), "--features", str(args.probe_features),
               "--device", args.device, "--spec", str(args.spec), "--output", str(output)]
    if baseline:
        command += ["--compare", str(baseline), "--report", str(report)]
    environment = manager.client_env if mps else dict(manager.client_env)
    if not mps:
        for key in list(environment):
            if key.startswith("CUDA_MPS_"):
                environment.pop(key)
    with output.with_suffix(".log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   cwd=PROJECT, start_new_session=True)
        processes = [(process, log, output.parent)]
        started = time.monotonic()
        try:
            while process.poll() is None:
                if mps:
                    manager.snapshot()
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError("MPS parity probe exceeded bound")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"Parity probe failed with {process.returncode}; see {output.with_suffix('.log')}")
        finally:
            if mps:
                manager.terminate_owned(processes)
            else:
                BENCH_ORIGINAL_TERMINATE(processes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=PROJECT / "runs/calibration/features")
    parser.add_argument("--probe-features", type=Path, default=PROJECT / "data/remote/features_research_dinov2_fp32")
    parser.add_argument("--probe-script", type=Path, default=PROJECT / "scripts/tune_mps_parity.py")
    parser.add_argument("--baseline-probe", type=Path,
                        help="Reuse a completed non-MPS baseline; the MPS probe requires exact metadata identity")
    parser.add_argument("--spec", type=Path, default=PROJECT / "configs/experiments/research_core.json")
    parser.add_argument("--baseline16", type=Path, default=PROJECT / "artifacts/environment/training_concurrency_16")
    parser.add_argument("--control", default="/usr/bin/nvidia-cuda-mps-control")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose fresh MPS diagnostic evidence directory")
    if not 1 <= args.timeout <= 600:
        parser.error("Bound timeout to 1–600 seconds per probe/candidate")
    old_plan = BENCH.read(args.baseline16 / "plan.json")
    if old_plan["features_manifest_sha256"] != BENCH.sha(args.features / "manifest.json"):
        raise ValueError("MPS workload must use the same real feature cache as the completed baseline16")
    if old_plan["script_sha256"] != BENCH.sha(BENCH.__file__):
        raise ValueError("MPS throughput implementation differs from the preserved baseline16 script")
    args.output.mkdir(parents=True)
    shutil.copyfile(__file__, args.output / "mps_script_snapshot.py")
    shutil.copyfile(BENCH.__file__, args.output / "concurrency_script_snapshot.py")
    if args.probe_script.is_file():
        shutil.copyfile(args.probe_script, args.output / "parity_script_snapshot.py")
    evidence = {"purpose": "Single final 16-client MPS scheduling diagnostic; parity gate precedes throughput",
                "mps_control": args.control, "mps_version": "installed legacy-v2 interface",
                "wrapper_sha256": BENCH.sha(__file__), "benchmark_sha256": BENCH.sha(BENCH.__file__),
                "probe_sha256": BENCH.sha(args.probe_script) if args.probe_script.is_file() else None,
                "baseline16_summary_sha256": BENCH.sha(args.baseline16 / "summary.json"),
                "baseline16_plan_sha256": BENCH.sha(args.baseline16 / "plan.json"),
                "baseline16": str(args.baseline16.resolve()), "features": str(args.features.resolve()),
                "probe_features": str(args.probe_features.resolve()), "official_termination_reference": DOCS,
                "active_thread_percentage": "default 100; environment override unset",
                "compute_mode": "unchanged", "max_owned_cpu_rss_gib": 48, "dry_run": args.dry_run}
    if args.baseline_probe:
        evidence.update(reused_baseline_probe=str(args.baseline_probe.resolve()),
                        reused_baseline_probe_sha256=BENCH.sha(args.baseline_probe))
    BENCH.write(args.output / "mps_plan.json", evidence)
    if args.dry_run:
        print(json.dumps(evidence, indent=2))
        return
    if not args.probe_script.is_file():
        raise FileNotFoundError(args.probe_script)
    existing = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True).stdout
    if any(re.search(r"^\s*\d+\s+\S*nvidia-cuda-mps-(control|server)(\s|$)", line) for line in existing.splitlines()):
        raise RuntimeError("An existing MPS service is active; isolated trial requires an idle GPU/service")
    mode_command = ["nvidia-smi", f"--id={args.gpu_index}", "--query-gpu=compute_mode", "--format=csv,noheader"]
    before_mode = subprocess.run(mode_command, capture_output=True, text=True, check=True).stdout.strip()
    manager = MPS(args.output, args.control, args.gpu_index)
    evidence.update(private_directory=str(manager.private), private_directory_mode="0700", compute_mode_before=before_mode)
    BENCH.write(args.output / "mps_plan.json", evidence)
    previous_env, previous_argv = dict(os.environ), list(sys.argv)
    original_sample = BENCH.gpu_sample
    original_signals = {}
    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"MPS wrapper received signal {signum}")
    for sig in (signal.SIGINT, signal.SIGTERM):
        original_signals[sig] = signal.signal(sig, interrupt)
    failure = None
    try:
        if args.baseline_probe:
            shutil.copyfile(args.baseline_probe, args.output / "baseline.pt")
        else:
            run_probe(manager, args, args.output / "baseline.pt")
        manager.start()
        run_probe(manager, args, args.output / "mps.pt", args.output / "baseline.pt", args.output / "parity.json", mps=True)
        if not BENCH.read(args.output / "parity.json").get("passed", BENCH.read(args.output / "parity.json").get("passes", False)):
            raise RuntimeError("MPS numerical parity gate rejected throughput trial")
        os.environ.clear()
        os.environ.update(manager.client_env)
        BENCH.terminate_owned = manager.terminate_owned
        def sample(index):
            manager.snapshot()
            return original_sample(index)
        BENCH.gpu_sample = sample
        sys.argv = [BENCH.__file__, "--features", str(args.features), "--spec", str(args.spec),
                    "--output", str(args.output / "throughput"), "--workers", "16", "--skip-frame-baseline",
                    "--max-cpu-rss-gib", "48", "--timeout", str(args.timeout), "--device", args.device,
                    "--gpu-index", str(args.gpu_index), "--candidate-reason", "Single final root-authorized16-client MPS trial after strict output/state/gradient parity"]
        BENCH.main()
        manager.snapshot(force=True)
        if manager.max_clients < 16:
            raise RuntimeError(f"MPS participation proof observed only {manager.max_clients} clients; cannot claim 16-client MPS timing")
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        sys.argv = previous_argv
        os.environ.clear()
        os.environ.update(previous_env)
        BENCH.gpu_sample, BENCH.terminate_owned = original_sample, BENCH_ORIGINAL_TERMINATE
        try:
            manager.shutdown()
        except BaseException as error:
            failure = (failure or "") + f"; teardown failure: {error}"
        for sig, handler in original_signals.items():
            signal.signal(sig, handler)
        if manager.logs.exists():
            shutil.copytree(manager.logs, args.output / "mps_logs", dirs_exist_ok=True)
    after_mode = subprocess.run(mode_command, capture_output=True, text=True, check=True).stdout.strip()
    result = {"status": "failed" if failure else "completed", "failure": failure,
              "max_observed_mps_clients": manager.max_clients, "owned_daemon_pid": manager.daemon_pid,
              "compute_mode_before": before_mode, "compute_mode_after": after_mode,
              "compute_mode_unchanged": before_mode == after_mode,
              "teardown": BENCH.read(args.output / "teardown.json"),
              "mps_plan_sha256": BENCH.sha(args.output / "mps_plan.json"),
              "scientific_source_modified": False, "no_retries_or_resumes_after_mps_fault": True}
    BENCH.write(args.output / "mps_summary.json", result)
    print(json.dumps(result, indent=2))
    if failure or before_mode != after_mode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
