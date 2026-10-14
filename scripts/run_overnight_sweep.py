#!/usr/bin/env python3
"""Run the validation-only depth and recurrent-state sweep, with safe resume."""
from __future__ import annotations

import argparse
import codecs
import csv
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from poultry.common import (  # noqa: E402
    digest,
    fingerprint,
    load_config,
    merge,
    read_json,
    state_bytes,
    write_json,
)
from poultry.data.store import load_manifest  # noqa: E402
from poultry.deployment.checks import doctor  # noqa: E402
from poultry.data.temporal import materialize_temporal_view  # noqa: E402
from poultry.models.temporal import build_model  # noqa: E402


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--spec", type=Path, default=PROJECT / "configs/experiments/overnight_capacity.json"
    )
    value.add_argument("--features", type=Path)
    value.add_argument("--output", type=Path, default=PROJECT / "runs/overnight_capacity")
    value.add_argument("--batch-size", type=int, default=16)
    value.add_argument("--epochs", type=int, default=50)
    value.add_argument("--patience", type=int, default=10)
    value.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    value.add_argument(
        "--interval-seeds",
        type=int,
        nargs="+",
        help="Seeds for stride-2/3 interval ablations; default comes from the sweep spec (seed 0)",
    )
    value.add_argument("--device", default="cuda")
    value.add_argument(
        "--stages",
        nargs="+",
        choices=("core", "interval"),
        default=["core", "interval"],
        help="Run the core capacity/state sweep, interval ablation, or both",
    )
    value.add_argument(
        "--dry-run", action="store_true", help="Print the frozen design without writing or training"
    )
    value.add_argument(
        "--fail-fast", action="store_true", help="Stop after the first failed independent run"
    )
    return value


def default_features():
    local = PROJECT / "data/research_features_local_fp32"
    remote = PROJECT / "data/remote/features_research_dinov2_fp32"
    return local if (local / "manifest.json").is_file() else remote


def utc():
    return datetime.now(timezone.utc).isoformat()


def make_plan(args):
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 0:
        raise ValueError("Batch size and epochs must be positive; patience must be nonnegative")
    if not args.seeds or len(args.seeds) != len(set(args.seeds)) or min(args.seeds) < 0:
        raise ValueError("Seeds must be distinct nonnegative integers")
    features = (args.features or default_features()).resolve()
    manifest_path = features / "manifest.json"
    schema_path = features / "label_schema.json"
    if not manifest_path.is_file() or not schema_path.is_file():
        raise FileNotFoundError(f"Prepared feature cache is incomplete: {features}")
    manifest = load_manifest(features)
    schema = read_json(schema_path)
    input_dim = manifest["feature_contract"]["encoder"]["feature_dim"]
    classes = len(schema["actions"])
    source_fps = manifest["sample_fps"]
    spec_path = args.spec.resolve()
    spec = load_config(spec_path)
    if spec.get("evaluation_split") != "val":
        raise ValueError("The overnight architecture sweep must remain validation-only")
    training = merge(
        spec.get("training", {}),
        {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "amp": args.device.startswith("cuda"),
        },
    )
    output = args.output.resolve()
    runs = []
    kernel_configs = []

    def add_run(name, relative, seed, features_path, stride, suite):
        source = (PROJECT / relative).resolve()
        base = load_config(source)
        if base["model"]["family"] in {"mamba2", "gated_delta"}:
            kernel_configs.append(str(source))
        config = merge(base, {"training": training})
        if stride > 1:
            config["training"]["batch_size"] = args.batch_size * stride
            config["training"]["chunk_steps"] = max(
                1, round(base["training"]["chunk_steps"] / stride)
            )
        config["training"]["seed"] = seed
        config["observability"] = {
            "run_name": f"{output.name}/{suite}/{name}/seed{seed}",
            "tensorboard_dir": str((PROJECT / "artifacts/training/tensorboard").resolve()),
        }
        model = build_model(config["model"], input_dim, classes).eval()
        with torch.no_grad():
            _, state = model.step(torch.zeros(1, input_dim))
        run = output / suite / name / f"seed{seed}"
        runs.append(
            {
                "name": name,
                "seed": seed,
                "suite": suite,
                "temporal_stride": stride,
                "sample_fps": source_fps / stride,
                "features": str(features_path),
                "run": str(run),
                "fit": str(run / "fit"),
                "config_path": str(run / "resolved_config.json"),
                "source_config": str(source),
                "family": config["model"]["family"],
                "parameters": model.description()["parameters"],
                "one_step_state_bytes_batch1_fp32": state_bytes(state),
                "config": config,
            }
        )

    if "core" in args.stages:
        for name, relative in spec["models"].items():
            for seed in args.seeds:
                add_run(name, relative, seed, features, 1, "core")

    temporal_views = []
    interval = spec.get("interval_sweep", {})
    interval_seeds = args.interval_seeds or interval.get("seeds", [0])
    if (
        not interval_seeds
        or len(interval_seeds) != len(set(interval_seeds))
        or min(interval_seeds) < 0
    ):
        raise ValueError("Interval seeds must be distinct nonnegative integers")
    strides = interval.get("strides", []) if "interval" in args.stages else []
    for stride in strides:
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 2:
            raise ValueError("Interval sweep strides must be integers of at least two")
        view = output / "feature_views" / f"stride{stride}"
        temporal_views.append({"stride": stride, "path": str(view)})
        for name, relative in interval.get("models", {}).items():
            for seed in interval_seeds:
                add_run(f"{name}_stride{stride}", relative, seed, view, stride, "interval")
    return {
        "format_version": 1,
        "purpose": spec.get("purpose"),
        "selection_split": "val",
        "test_set_used": False,
        "features": str(features),
        "feature_manifest_sha256": digest(manifest_path),
        "label_schema_sha256": digest(schema_path),
        "spec": str(spec_path),
        "spec_sha256": digest(spec_path),
        "output": str(output),
        "device": args.device,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "stages": args.stages,
        "seeds": args.seeds,
        "interval_seeds": interval_seeds,
        "temporal_views": temporal_views,
        "kernel_configs": list(dict.fromkeys(kernel_configs)),
        "runs": runs,
    }


def concise_plan(plan):
    seen = set()
    models = []
    for run in plan["runs"]:
        if run["name"] in seen:
            continue
        seen.add(run["name"])
        model = run["config"]["model"]
        models.append(
            {
                "name": run["name"],
                "family": run["family"],
                "hidden_dim": model.get("hidden_dim"),
                "layers": model.get("layers"),
                "state_dim": model.get("state_dim"),
                "heads": model.get("heads"),
                "head_dim": model.get("head_dim"),
                "value_expand": model.get("value_expand"),
                "temporal_stride": run["temporal_stride"],
                "sample_fps": run["sample_fps"],
                "batch_size": run["config"]["training"]["batch_size"],
                "chunk_steps": run["config"]["training"]["chunk_steps"],
                "parameters": run["parameters"],
                "one_step_state_bytes_batch1_fp32": run[
                    "one_step_state_bytes_batch1_fp32"
                ],
            }
        )
    return {
        "purpose": plan["purpose"],
        "features": plan["features"],
        "output": plan["output"],
        "selection_split": plan["selection_split"],
        "test_set_used": plan["test_set_used"],
        "batch_size": plan["batch_size"],
        "epochs": plan["epochs"],
        "patience": plan["patience"],
        "stages": plan["stages"],
        "seeds": plan["seeds"],
        "interval_seeds": plan["interval_seeds"],
        "training_runs": len(plan["runs"]),
        "models": models,
    }


def materialize(plan):
    output = Path(plan["output"])
    plan_path = output / "sweep_plan.json"
    if plan_path.is_file():
        saved = read_json(plan_path)
        if saved != plan:
            raise ValueError(
                "Existing sweep plan differs from this invocation; "
                f"choose a fresh --output: {output}"
            )
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Sweep output has no plan and is not empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        write_json(plan_path, plan)
    for view in plan["temporal_views"]:
        view_path = Path(view["path"])
        if (
            view_path.exists()
            and any(view_path.iterdir())
            and not (view_path / "temporal_view.json").is_file()
        ):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            quarantine = output / "quarantine" / f"stride{view['stride']}-{stamp}"
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(view_path), str(quarantine))
            print(f"Archived an incomplete temporal view at {quarantine}", flush=True)
        materialize_temporal_view(plan["features"], view_path, view["stride"])
    for run in plan["runs"]:
        run_path = Path(run["run"])
        run_path.mkdir(parents=True, exist_ok=True)
        config_path = Path(run["config_path"])
        if config_path.is_file() and read_json(config_path) != run["config"]:
            raise ValueError(f"Resolved configuration changed: {config_path}")
        write_json(config_path, run["config"])
    return fingerprint(plan)


def run_process(command, log_path, interrupt):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process = None
    with log_path.open("a", buffering=1) as logfile:
        header = f"\n=== START {utc()} ===\n{' '.join(map(str, command))}\n"
        sys.stdout.write(header)
        sys.stdout.flush()
        logfile.write(header)
        process = subprocess.Popen(
            list(map(str, command)),
            cwd=PROJECT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )
        interrupt["process"] = process
        if interrupt["signum"] is not None:
            os.killpg(process.pid, interrupt["signum"])
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            block = os.read(process.stdout.fileno(), 65536)
            if not block:
                break
            message = decoder.decode(block)
            sys.stdout.write(message)
            sys.stdout.flush()
            logfile.write(message.replace("\r\n", "\n").replace("\r", "\n"))
            logfile.flush()
        message = decoder.decode(b"", final=True)
        sys.stdout.write(message)
        logfile.write(message)
        process.stdout.close()
        code = process.wait()
        footer = f"\n=== EXIT {code} {utc()} ===\n"
        sys.stdout.write(footer)
        sys.stdout.flush()
        logfile.write(footer)
    interrupt["process"] = None
    return code


def completed(run):
    fit = Path(run["fit"])
    required = ("best.pt", "last.pt", "history.json", "training_summary.json", "run.json")
    if not all((fit / name).is_file() for name in required):
        return False
    summary = read_json(fit / "training_summary.json")
    return summary.get("stop_reason") in {"early_stopping", "epochs_completed"}


def quarantine_uncheckpointed(run):
    fit = Path(run["fit"])
    if not fit.exists() or not any(fit.iterdir()) or (fit / "last.pt").is_file():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = Path(run["run"]) / "quarantine" / f"fit-{stamp}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(fit), str(destination))
    print(f"Archived an interrupted pre-checkpoint attempt at {destination}", flush=True)


def summary_rows(plan):
    rows = []
    for run in plan["runs"]:
        fit = Path(run["fit"])
        history_path = fit / "history.json"
        summary_path = fit / "training_summary.json"
        history = read_json(history_path) if history_path.is_file() else []
        summary = read_json(summary_path) if summary_path.is_file() else {}
        best_index = None
        if history:
            best_index = max(
                range(len(history)),
                key=lambda index: history[index]["validation"]["macro_f1"],
            )
        best = history[best_index] if best_index is not None else {}
        final = history[-1] if history else {}
        best_val = best.get("validation", {}).get("macro_f1")
        final_val = final.get("validation", {}).get("macro_f1")
        rows.append(
            {
                "model": run["name"],
                "family": run["family"],
                "seed": run["seed"],
                "suite": run["suite"],
                "temporal_stride": run["temporal_stride"],
                "sample_fps": run["sample_fps"],
                "batch_size": run["config"]["training"]["batch_size"],
                "chunk_steps": run["config"]["training"]["chunk_steps"],
                "parameters": run["parameters"],
                "one_step_state_bytes_batch1_fp32": run[
                    "one_step_state_bytes_batch1_fp32"
                ],
                "status": "complete" if completed(run) else ("partial" if history else "pending"),
                "best_epoch": best_index + 1 if best_index is not None else None,
                "epochs_completed": len(history),
                "stop_reason": summary.get("stop_reason"),
                "train_ce_at_best": best.get("supervised_ce_per_frame"),
                "final_train_ce": final.get("supervised_ce_per_frame"),
                "best_val_macro_f1": best_val,
                "final_val_macro_f1": final_val,
                "val_drop_from_best": best_val - final_val
                if best_val is not None and final_val is not None
                else None,
                "final_gradient_norm": final.get("gradient_norm"),
                "train_seconds": summary.get("train_seconds"),
                "validation_seconds": summary.get("validation_seconds"),
                "peak_gpu_gib": summary.get("training_peak_gpu_bytes", 0) / 2**30
                if summary.get("training_peak_gpu_bytes") is not None
                else None,
            }
        )
    return rows


def write_summary(plan):
    output = Path(plan["output"])
    rows = summary_rows(plan)
    write_json(output / "summary.json", {"selection_split": "val", "rows": rows})
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preflight(plan, plan_hash, interrupt, fail_fast=False):
    output = Path(plan["output"])
    directory = output / "preflight"
    directory.mkdir(parents=True, exist_ok=True)
    doctor_path = directory / "doctor.json"
    if not doctor_path.is_file() or read_json(doctor_path).get("sweep_plan_hash") != plan_hash:
        print("Verifying the complete feature cache before training...", flush=True)
        report = doctor(plan["features"], checksums=True)
        write_json(doctor_path, {**report, "sweep_plan_hash": plan_hash})
    kernel_directory = directory / "kernels"
    kernel_directory.mkdir(exist_ok=True)
    failures = []
    for config in plan["kernel_configs"]:
        if interrupt["signum"] is not None:
            break
        name = Path(config).stem
        kernel_path = kernel_directory / f"{name}.json"
        valid_kernel_report = False
        if kernel_path.is_file():
            report = read_json(kernel_path)
            valid_kernel_report = (
                report.get("sweep_plan_hash") == plan_hash
                and report.get("source_config") == config
                and all(row.get("passed") for row in report.get("checks", []))
            )
        if valid_kernel_report:
            continue
        command = [
            sys.executable,
            "-u",
            "-m",
            "poultry",
            "check-kernels",
            "--configs",
            config,
            "--output",
            str(kernel_path),
        ]
        code = run_process(command, kernel_directory / f"{name}.log", interrupt)
        if code:
            failures.append(config)
            print(
                f"Kernel parity failed for {config}; its training runs will be skipped",
                flush=True,
            )
            if fail_fast:
                break
            continue
        report = read_json(kernel_path)
        report["sweep_plan_hash"] = plan_hash
        report["source_config"] = config
        write_json(kernel_path, report)
    write_json(
        directory / "kernel_summary.json",
        {
            "sweep_plan_hash": plan_hash,
            "checked": plan["kernel_configs"],
            "failed": failures,
        },
    )
    return failures


def execute(plan, fail_fast=False):
    if not plan["device"].startswith("cuda"):
        raise ValueError("This optimized overnight sweep requires a CUDA device")
    output = Path(plan["output"])
    lock_path = PROJECT / "artifacts/train_model.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    interrupt = {"signum": None, "process": None}
    previous_handlers = {}

    def forward(signum, _frame):
        if interrupt["signum"] is None:
            interrupt["signum"] = signum
        process = interrupt["process"]
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another training launcher owns {lock_path}") from error
        lock.seek(0)
        lock.truncate()
        lock.write(f"pid={os.getpid()} overnight_sweep={output}\n")
        lock.flush()
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.signal(signum, forward)
            plan_hash = fingerprint(plan)
            failed_kernel_configs = set(preflight(plan, plan_hash, interrupt, fail_fast))
            failures = [
                {"source_config": config, "failure": "kernel_parity"}
                for config in failed_kernel_configs
            ]
            queued_runs = [] if fail_fast and failures else plan["runs"]
            for index, run in enumerate(queued_runs, 1):
                if interrupt["signum"] is not None:
                    break
                label = f"[{index}/{len(plan['runs'])}] {run['name']} seed {run['seed']}"
                if run["source_config"] in failed_kernel_configs:
                    print(f"{label}: skipped after kernel parity failure", flush=True)
                    if fail_fast:
                        break
                    continue
                if completed(run):
                    print(f"{label}: verified complete, skipping", flush=True)
                    write_summary(plan)
                    continue
                quarantine_uncheckpointed(run)
                fit = Path(run["fit"])
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "poultry",
                    "train",
                    "--features",
                    run["features"],
                    "--config",
                    run["config_path"],
                    "--output",
                    run["fit"],
                    "--device",
                    plan["device"],
                ]
                if (fit / "last.pt").is_file():
                    command += ["--resume", str(fit / "last.pt")]
                print(f"{label}: {'resuming' if '--resume' in command else 'starting'}", flush=True)
                code = run_process(command, Path(run["run"]) / "train.log", interrupt)
                if code or not completed(run):
                    failures.append({"model": run["name"], "seed": run["seed"], "exit": code})
                    print(f"{label}: failed; continuing to the next independent run", flush=True)
                    write_summary(plan)
                    if fail_fast:
                        break
                    continue
                print(f"{label}: complete", flush=True)
                write_summary(plan)
            write_summary(plan)
            write_json(
                output / "sweep_status.json",
                {
                    "updated_at": utc(),
                    "interrupted_signal": interrupt["signum"],
                    "failures": failures,
                    "complete": sum(completed(run) for run in plan["runs"]),
                    "total": len(plan["runs"]),
                    "selection_split": "val",
                    "test_set_used": False,
                },
            )
            if interrupt["signum"] is not None:
                return 128 + interrupt["signum"]
            return 1 if failures else 0
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


def main():
    args = parser().parse_args()
    plan = make_plan(args)
    print(json.dumps(concise_plan(plan), indent=2), flush=True)
    if args.dry_run:
        return 0
    materialize(plan)
    return execute(plan, args.fail_fast)


if __name__ == "__main__":
    raise SystemExit(main())
