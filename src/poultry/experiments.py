"""Materialize reviewable experiment commands before optional execution."""

import math
import os
import pickle
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from poultry.common import digest, fingerprint, load_config, merge, read_json, write_json


def plan_experiments(spec_path, features, output, execute=False, device="cuda"):
    spec = load_config(spec_path)
    evaluation_split = spec.get("evaluation_split", "test")
    if evaluation_split not in {"val", "test"}:
        raise ValueError("evaluation_split must be val or test")
    output = Path(output)
    if (output / "experiment_plan.json").exists():
        raise FileExistsError("Select a fresh experiment destination")
    output.mkdir(parents=True, exist_ok=True)
    commands = [[sys.executable, "-m", "poultry", "doctor", "--data", str(features), "--checksums"]]
    for name, model_path in spec["models"].items():
        for seed in spec["seeds"]:
            run = output / name / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            if spec["kind"] == "train":
                config = merge(load_config(model_path), {"training": spec.get("training", {})})
                config["training"]["seed"] = seed
                config_path = run / "resolved_config.json"
                write_json(config_path, config)
                fit = run / "fit"
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "poultry",
                        "train",
                        "--features",
                        str(features),
                        "--config",
                        str(config_path),
                        "--output",
                        str(fit),
                        "--device",
                        device,
                    ]
                )
                checkpoint = fit / "best.pt"
            elif spec["kind"] == "evaluate":
                checkpoint = Path(spec["checkpoint_template"].format(model=name, seed=seed))
            else:
                raise ValueError("Experiment kind must be train or evaluate")
            for protocol in spec.get("protocols", [{"mode": "stream", "name": "stream"}]):
                protocol = dict(protocol)
                protocol_name = protocol.pop("name")
                oracle_reset = protocol.pop("oracle_occlusion_reset_seconds", None)
                if protocol["mode"] == "random_reset":
                    protocol["seed"] = seed
                protocol_file = run / f"protocol_{protocol_name}.json"
                write_json(protocol_file, protocol)
                evaluated = run / protocol_name / "evaluation"
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "poultry",
                        "evaluate",
                        "--features",
                        str(features),
                        "--checkpoint",
                        str(checkpoint),
                        "--split",
                        evaluation_split,
                        "--protocol",
                        str(protocol_file),
                        "--output",
                        str(evaluated),
                        "--device",
                        device,
                    ]
                )
                if oracle_reset is not None:
                    commands[-1] += ["--oracle-occlusion-reset-seconds", str(oracle_reset)]
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "poultry",
                        "analyze",
                        "--evaluation",
                        str(evaluated),
                        "--output",
                        str(run / protocol_name / "analysis"),
                    ]
                )
                if spec.get("benchmark", True):
                    commands.append(
                        [
                            sys.executable,
                            "-m",
                            "poultry",
                            "benchmark",
                            "--checkpoint",
                            str(checkpoint),
                            "--protocol",
                            str(protocol_file),
                            "--fps",
                            str(spec.get("sample_fps", 5)),
                            "--lengths",
                            *map(str, spec.get("stream_lengths", [100, 1000, 10000])),
                            "--output",
                            str(run / protocol_name / "benchmark"),
                            "--device",
                            device,
                        ]
                    )
    payload = {
        "spec": spec,
        "features": str(features),
        "commands": commands,
        "execution_requested": execute,
    }
    write_json(output / "experiment_plan.json", payload)
    if execute:
        for command in commands:
            print("Running: " + " ".join(command), flush=True)
            subprocess.run(command, check=True)
    return payload

# The research driver is deliberately separate from the small legacy sweep API above.
# A task is complete only when its checked outputs have a matching completion receipt.


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _digest_input(path):
    """Local Hugging Face weights are directories; include every non-hidden file."""
    path = Path(path)
    if path.is_file():
        return digest(path)
    if path.is_dir():
        files = {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*"))
                 if p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts)}
        if not files:
            raise ValueError(f"Input directory contains no files: {path}")
        return fingerprint(files)
    raise FileNotFoundError(path)


def source_contract(project):
    """Hash actual source, including uncommitted edits; git HEAD alone is insufficient."""
    project = Path(project).resolve()
    paths = sorted((project / "src").rglob("*.py"))
    paths += [project / "scripts" / "run_research.py", project / "pyproject.toml"]
    return {str(path.relative_to(project)): digest(path) for path in paths if path.is_file()}


def freeze_research(spec_path, features, output, device="cuda", project=None,
                    data=None, raw_root=None, encoder=None, weights=None):
    """Freeze all configurations and test protocols before executing any final test."""
    from poultry.data.store import load_manifest, verify_feature_contract
    from poultry.models.capacity import match_capacity

    project = Path(project or Path.cwd()).resolve()
    features, output = Path(features).resolve(), Path(output).resolve()
    if (output / "research_manifest.json").exists():
        raise FileExistsError("Research manifest already frozen; use --execute/--status to resume")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Freeze requires a fresh research output directory")
    spec = load_config(spec_path)
    seeds = spec.get("seeds", [0, 1, 2])
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Final research comparison requires at least three distinct seeds")
    manifest = load_manifest(features)
    feature_hash = verify_feature_contract(features, manifest)
    if float(manifest["sample_fps"]) != float(spec.get("sample_fps", 5)):
        raise ValueError("Research feature FPS differs from the frozen experimental protocol")
    if not any(r["split"] == "test" for r in manifest["sequences"]):
        raise ValueError("Final research feature cache has no test sequences")
    if spec.get("end_to_end", True) and not all((data, raw_root, encoder, weights)):
        raise ValueError("Full research freeze requires --data, --raw-root, --encoder and --weights")
    output.mkdir(parents=True)
    configs = output / "frozen_configs"
    training = spec.get("training", {})
    model_paths = spec["models"]
    models = {name: merge(load_config(project / path), {"training": training})
              for name, path in model_paths.items()}
    families = ["tcn", "transformer", "mamba2", "gated_delta"]
    if set(models) != {"frame", *families}:
        raise ValueError("Research core requires frame/TCN/Transformer/Mamba-2/Gated DeltaNet")
    # Capacity search uses the frozen feature dimension and full label count.
    target_path = configs / "capacity_target.json"
    write_json(target_path, models["transformer"])
    old_cwd = Path.cwd()
    try:
        os.chdir(project)
        match_capacity(features, configs / "matched", target_path)
    finally:
        os.chdir(old_cwd)
    matched = {}
    for name in families:
        config = load_config(configs / "matched" / f"{name}.json")
        config["model"]["backend"] = models[name]["model"].get("backend", "reference")
        config["training"] = models[name]["training"]
        matched[name] = config
    sizes = {}
    for family in ("mamba2", "gated_delta"):
        for label, override in spec["recurrent_sizes"].items():
            config = merge(models[family], {"model": override})
            if family == "gated_delta":
                config["model"]["heads"] = config["model"]["hidden_dim"] // config["model"]["head_dim"]
            sizes[f"{family}_{label}"] = config
    suites = {
        "main": models,
        "capacity": matched,
        "capacity_sizes": sizes,
        "weighted_loss": {name: merge(config, {"training": {"loss": "weighted_ce"}})
                          for name, config in models.items()},
        "posture_auxiliary": {name: merge(config, {"training": {"posture_weight": spec.get("posture_weight", .2)}})
                              for name, config in models.items()},
    }
    tasks, train_ids, checkpoints = [], [], {}

    def add(identifier, stage, kind, command, destination, dependencies=(), inputs=(), **extra):
        tasks.append({"id": identifier, "stage": stage, "kind": kind,
                      "command": list(map(str, command)), "output": str(destination),
                      "dependencies": list(dependencies), "inputs": list(map(str, inputs)), **extra})
        return identifier

    def cli(*args):
        return [sys.executable, "-u", "-m", "poultry", *args]

    doctor_id = add("preflight/doctor", "preflight", "doctor",
                    cli("doctor", "--data", features, "--checksums"), output / "preflight")
    add("preflight/audit", "preflight", "audit",
        cli("audit", "--data", features, "--output", output / "audit", "--plots"),
        output / "audit", [doctor_id])
    kernel_configs = []
    seen_kernel_models = set()
    for suite, suite_models in suites.items():
        for name, config in suite_models.items():
            if config["model"]["family"] in {"mamba2", "gated_delta"}:
                model_hash = fingerprint(config["model"])
                if model_hash not in seen_kernel_models:
                    seen_kernel_models.add(model_hash)
                    path = configs / "kernel_checks" / f"{suite}_{name}.json"
                    write_json(path, config)
                    kernel_configs.append(path)
    kernel_id = add("preflight/kernels", "preflight", "check-kernels",
                    cli("check-kernels", "--configs", *kernel_configs,
                        "--output", output / "kernel_checks" / "kernel_parity.json"),
                    output / "kernel_checks", [doctor_id], kernel_configs)
    for suite, suite_models in suites.items():
        for name, base in suite_models.items():
            for seed in seeds:
                run = output / suite / name / f"seed{seed}"
                config = merge(base, {"training": {"seed": seed},
                                      "observability": {"run_name": f"{suite}/{name}/seed{seed}"}})
                config_path = configs / suite / name / f"seed{seed}.json"
                write_json(config_path, config)
                fit = run / "fit"
                task_id = add(f"{suite}/{name}/seed{seed}/train", f"{suite}_train", "train",
                              cli("train", "--features", features, "--config", config_path,
                                  "--output", fit, "--device", device), fit, [doctor_id, kernel_id],
                              [config_path], config=config, feature_contract_hash=feature_hash,
                              split_hash=fingerprint(manifest["split_definition"]))
                checkpoints[(suite, name, seed)] = (fit / "best.pt", task_id)
                train_ids.append(task_id)

    def evaluation(suite, name, seed, protocol, source_suite="main", benchmark=False):
        protocol = dict(protocol)
        label = protocol.pop("name")
        oracle = protocol.pop("oracle_occlusion_reset_seconds", None)
        if protocol["mode"] == "random_reset":
            protocol["seed"] = seed
        run = output / suite / name / f"seed{seed}" / label
        protocol_path = configs / "protocols" / suite / name / f"seed{seed}_{label}.json"
        write_json(protocol_path, protocol)
        checkpoint, fit_id = checkpoints[(source_suite, name, seed)]
        evaluated = run / "evaluation"
        command = cli("evaluate", "--features", features, "--checkpoint", checkpoint,
                      "--split", "test", "--protocol", protocol_path, "--output", evaluated,
                      "--device", device)
        trained_model = suites[source_suite][name]["model"]
        if trained_model["family"] in {"mamba2", "gated_delta"}:
            backend = trained_model.get("backend", "reference")
            if backend not in {"reference", "mamba_ssm", "fla"}:
                raise ValueError(f"Unsupported frozen accuracy backend: {backend}")
            command += ["--backend", backend]
        chunk = spec.get("evaluation_chunk_size")
        chunk_supported = (protocol["mode"] in {"stream", "periodic_reset", "random_reset", "cached_window"}
                           or (protocol["mode"] == "replay_window" and oracle is None))
        if chunk and chunk_supported:
            command += ["--chunk-size", str(chunk)]
        if oracle is not None:
            command += ["--oracle-occlusion-reset-seconds", str(oracle)]
        eid = add(f"{suite}/{name}/seed{seed}/{label}/evaluate", f"{suite}_test", "evaluate",
                  command, evaluated, [fit_id], [checkpoint, protocol_path],
                  split="test", feature_contract_hash=feature_hash,
                  split_hash=fingerprint(manifest["split_definition"]),
                  expected_sequences=sum(r["split"] == "test" for r in manifest["sequences"]))
        add(f"{suite}/{name}/seed{seed}/{label}/analyze", f"{suite}_test", "analyze",
            cli("analyze", "--evaluation", evaluated, "--output", run / "analysis"),
            run / "analysis", [eid], [evaluated / "evaluation.json"])
        if benchmark:
            full_history_attention = (suite == "context" and trained_model["family"] == "transformer"
                                      and protocol["mode"] == "stream"
                                      and protocol.get("transformer_full_history", False))
            scaling = suite in {"main", "capacity", "capacity_sizes"} or full_history_attention
            lengths = (spec.get("stream_lengths", [100, 1000, 10000]) if scaling
                       else spec.get("context_benchmark_lengths", [1000]))
            bench = run / "benchmark"
            add(f"{suite}/{name}/seed{seed}/{label}/benchmark", "systems", "benchmark",
                cli("benchmark", "--checkpoint", checkpoint, "--protocol", protocol_path,
                    "--features", features, "--lengths", *lengths, "--fps", manifest["sample_fps"],
                    "--hardware-label", spec.get("hardware_label", "desktop-gpu"),
                    "--output", bench, "--device", device), bench, [fit_id], [checkpoint, protocol_path],
                lengths=lengths)
            if protocol["mode"] == "replay_window" and trained_model["family"] in {"mamba2", "gated_delta"}:
                # One-current-frame replay API; native scan is neither future batching nor stream timing.
                tasks[-1]["command"] += ["--backend", trained_model.get("backend", "reference")]

    for suite, suite_models in suites.items():
        for name in suite_models:
            for seed in seeds:
                evaluation(suite, name, seed, {"mode": "stream", "name": "stream"}, suite,
                           benchmark=suite in {"main", "capacity", "capacity_sizes"})
    for suite in ("context", "reset", "cache_windows", "occlusion"):
        for name in (["transformer"] if suite == "cache_windows" else families):
            for seed in seeds:
                for protocol in spec["protocols"][suite]:
                    evaluation(suite, name, seed, protocol,
                               benchmark=suite in {"context", "cache_windows"})
    end_to_end_inputs = {}
    end_to_end = spec.get("end_to_end", True)
    if end_to_end:
        if not all((data, raw_root, encoder, weights)):
            raise ValueError("Full research freeze requires --data, --raw-root, --encoder and --weights")
        test_videos = sorted({r["video_stem"] for r in manifest["sequences"] if r["split"] == "test"})
        video = spec.get("end_to_end_video") or test_videos[0]
        if video not in test_videos:
            raise ValueError("The predeclared decoded video must contain test sequences")
        prepared_manifest = read_json(Path(data) / "manifest.json")
        video_file = next(r["video_file"] for r in manifest["sequences"] if r["video_stem"] == video)
        for path in (Path(data) / "manifest.json", Path(data) / "label_schema.json",
                     Path(raw_root) / video_file):
            end_to_end_inputs[str(path.resolve())] = digest(path)
        for row in prepared_manifest["sequences"]:
            if row["video_stem"] == video:
                path = Path(data) / row["sequence_file"]
                end_to_end_inputs[str(path.resolve())] = digest(path)
        for name in models:
            seed = seeds[0]  # Predeclared seed, never selected using test performance.
            checkpoint, fit_id = checkpoints[("main", name, seed)]
            destination = output / "end_to_end" / name / f"seed{seed}"
            live_id = add(f"end_to_end/{name}/seed{seed}", "end_to_end", "infer-video",
                cli("infer-video", "--data", Path(data).resolve(), "--raw-root", Path(raw_root).resolve(),
                    "--encoder", Path(encoder).resolve(), "--weights", Path(weights).resolve(),
                    "--checkpoint", checkpoint, "--video-stem", video, "--output", destination,
                    "--device", device, "--hardware-label", spec.get("hardware_label", "desktop-gpu")),
                destination, [fit_id], [checkpoint, Path(encoder).resolve(), Path(weights).resolve()],
                split="test", video_stem=video)
            reference = output / "main" / name / f"seed{seed}" / "stream" / "evaluation"
            comparison = destination / "comparison"
            add(f"end_to_end/{name}/seed{seed}/compare", "end_to_end", "compare-predictions",
                cli("compare-predictions", "--reference", reference, "--candidate", destination,
                    "--output", comparison / "comparison.json", "--tolerance", .001),
                comparison, [live_id, f"main/{name}/seed{seed}/stream/evaluate"],
                [reference / "evaluation.json", destination / "live_profile.json"],
                expected_matches=sum(r["split"] == "test" and r["video_stem"] == video for r in manifest["sequences"]))
    for suite in sorted(suites.keys() | {"context", "reset", "cache_windows", "occlusion"}):
        deps = [t["id"] for t in tasks if t["id"].startswith(suite + "/")]
        destination = output / "reports" / suite
        add(f"report/{suite}", "reports", "report",
            cli("report", "--root", output / suite, "--output", destination, "--plots"),
            destination, deps)
    contract = {
        "spec": spec, "features": str(features), "manifest_sha256": digest(features / "manifest.json"),
        "feature_contract_hash": feature_hash, "source": source_contract(project),
        "python": sys.executable, "device": device, "project": str(project),
        "tasks_hash": fingerprint(tasks),
        "config_sha256": {str(p): digest(p) for p in sorted(configs.rglob("*.json"))},
        "end_to_end_inputs": {**end_to_end_inputs, **{str(Path(p).resolve()): _digest_input(p) for p in (encoder, weights) if p}},
    }
    payload = {"format_version": 1, "frozen_at": _utc(), "contract": contract,
               "contract_hash": fingerprint(contract), "training_tasks": train_ids, "tasks": tasks,
               "deferred": spec.get("deferred", []), "stretch": spec.get("stretch", [])}
    write_json(output / "research_manifest.json", payload)
    write_json(output / "status.json", {"contract_hash": payload["contract_hash"], "tasks": {}})
    (output / "commands.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" +
                                       "\n".join(shlex.join(t["command"]) for t in tasks) + "\n")
    return payload


def _validate_contract(plan, verify_content=False):
    contract = plan["contract"]
    if (fingerprint(contract) != plan["contract_hash"] or
            fingerprint(plan["tasks"]) != contract["tasks_hash"]):
        raise ValueError("Frozen research contract was altered")
    if source_contract(contract["project"]) != contract["source"]:
        raise ValueError("Source changed since freeze; create a new research root")
    if digest(Path(contract["features"]) / "manifest.json") != contract["manifest_sha256"]:
        raise ValueError("Feature manifest changed since freeze")
    if sys.executable != contract["python"]:
        raise ValueError("Python interpreter changed since freeze")
    if verify_content:
        root = Path(contract["features"])
        for row in read_json(root / "manifest.json")["sequences"]:
            for key, checksum in (("sequence_file", "sequence_sha256"), ("feature_file", "feature_sha256")):
                if digest(root / row[key]) != row[checksum]:
                    raise ValueError(f"Feature cache content changed: {row[key]}")
    check_files = dict(contract["config_sha256"])
    if verify_content:
        check_files.update(contract["end_to_end_inputs"])
    for path, sha in check_files.items():
        if _digest_input(path) != sha:
            raise ValueError(f"Frozen input changed: {path}")


def _artifacts(task):
    """Reject success exit codes with incomplete outputs, including missing predictions."""
    destination, kind = Path(task["output"]), task["kind"]
    names = {
        "train": ["best.pt", "last.pt", "history.json", "training_summary.json", "run.json"],
        "evaluate": ["evaluation.json"], "analyze": ["analysis.json"],
        "benchmark": ["benchmark.json"], "infer-video": ["live_profile.json"],
        "report": ["report_manifest.json", "table2_quality.csv", "table5_per_class.csv", "table3_streaming.csv"],
        "audit": ["dataset_statistics.json"], "doctor": ["doctor_success.json"],
        "check-kernels": ["kernel_parity.json"], "compare-predictions": ["comparison.json"],
    }[kind]
    paths = [destination / name for name in names]
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Task produced no complete artifact: {path}")
        if path.suffix == ".json":
            read_json(path)
    if kind == "check-kernels":
        checks = read_json(destination / "kernel_parity.json")["checks"]
        if not checks or not all(row.get("passed") for row in checks):
            raise ValueError("Optimized kernel correctness checks failed")
    elif kind == "compare-predictions":
        result = read_json(destination / "comparison.json")
        if not result["passes"] or result["matched_sequences"] != task["expected_matches"]:
            raise ValueError("Decoded predictions fail complete selected-video comparison")
    elif kind == "evaluate":
        result = read_json(destination / "evaluation.json")
        if (result["feature_contract_hash"] != task["feature_contract_hash"]
                or result["split_hash"] != task["split_hash"]):
            raise ValueError("Evaluation changed feature/split contract")
        if result["split"] != task["split"] or len(result["sequences"]) != task["expected_sequences"]:
            raise ValueError("Evaluation omitted requested split sequences")
        ids = [row["sequence_id"] for row in result["sequences"]]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation repeated a sequence")
        paths += [destination / row["prediction_file"] for row in result["sequences"]]
    elif kind == "benchmark":
        result = read_json(destination / "benchmark.json")
        if result["input"] != "supplied cached features" or len(result["measurements"]) != len(task["lengths"]):
            raise ValueError("Research benchmark must use real features at every requested length")
        paths += [destination / f"latency_{length}.npy" for length in task["lengths"]]
    elif kind == "infer-video":
        if read_json(destination / "live_profile.json")["bird_observations"] < 1:
            raise ValueError("Decoded benchmark processed no bird observations")
        prediction_files = list((destination / "predictions").glob("*.csv"))
        if not prediction_files:
            raise ValueError("Decoded benchmark saved no predictions")
        paths += prediction_files
    elif kind == "train":
        import torch
        last = torch.load(destination / "last.pt", map_location="cpu", weights_only=True)
        best = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
        if last["config"] != task["config"] or best["config"] != task["config"]:
            raise ValueError("Training artifact config differs from frozen config")
        if (last["feature_contract_hash"] != task["feature_contract_hash"]
                or last["split_hash"] != task["split_hash"]
                or best["split_hash"] != task["split_hash"]):
            raise ValueError("Training artifacts changed feature/split contract")
        if best["epoch"] > last["epoch"] or best["feature_contract_hash"] != last["feature_contract_hash"]:
            raise ValueError("Best/last training checkpoints disagree")
        training = task["config"]["training"]
        metric = training.get("selection_metric", "macro_f1")
        history = last["history"]
        if not history or len(history) != last["epoch"] + 1:
            raise ValueError("Training checkpoint epoch/history disagree")
        scores = [entry["validation"][metric] for entry in history]
        if (any(entry["epoch"] != epoch for epoch, entry in enumerate(history))
                or not all(math.isfinite(score) for score in scores)):
            raise ValueError("Training checkpoint validation history is invalid")
        selected = max(range(len(scores)), key=scores.__getitem__)
        if (best["best_score"] != last["best_score"] or last["best_score"] != scores[selected]
                or best["epoch"] != selected or last["stale_epochs"] != last["epoch"] - selected):
            raise ValueError("Best/last selection score or epoch disagrees with validation history")
        core = ("macro_f1", "accuracy", "edit", "segment_f1_10", "segment_f1_25", "segment_f1_50")
        best_history = best["history"]
        if (len(best_history) != selected + 1 or best_history[-1]["epoch"] != selected
                or best["stale_epochs"] != 0 or any(
                    best_history[-1]["validation"][key] != history[selected]["validation"][key]
                    for key in core)):
            raise ValueError("Selected checkpoint metrics disagree with last validation history")
        if read_json(destination / "history.json") != history:
            raise ValueError("Saved training history differs from last checkpoint")
        validation_path = destination / "best_validation.json"
        if validation_path.is_file():
            validation = read_json(validation_path)["metrics"]
            if any(validation[key] != history[selected]["validation"][key] for key in core):
                raise ValueError("Best validation report differs from selected checkpoint metrics")
            paths.append(validation_path)
        exhausted = last["epoch"] + 1 >= training["epochs"]
        early_stopped = training.get("patience", 0) and last["stale_epochs"] >= training["patience"]
        if not (exhausted or early_stopped):
            raise ValueError("Training ended before epochs/early-stopping criterion")
    if kind in {"audit", "report"}:
        paths += [p for p in destination.rglob("*") if p.is_file()]
    return {str(path): digest(path) for path in dict.fromkeys(paths)}


def _input_hashes(task, receipts):
    return {"files": {p: _digest_input(p) for p in task["inputs"]},
            "dependencies": {name: fingerprint(receipts[name]) for name in task["dependencies"]}}


def verified_tasks(plan, output):
    """A changed dependency invalidates all downstream receipts, even if files still exist."""
    receipts = {}
    for task in plan["tasks"]:
        receipt_path = Path(output) / "receipts" / (task["id"] + ".json")
        if not receipt_path.is_file() or any(dep not in receipts for dep in task["dependencies"]):
            continue
        try:
            receipt = read_json(receipt_path)
            valid = (receipt["contract_hash"] == plan["contract_hash"] and
                     receipt["task_hash"] == fingerprint(task) and
                     receipt["inputs"] == _input_hashes(task, receipts) and
                     receipt["artifacts"] == _artifacts(task))
            if valid:
                receipts[task["id"]] = receipt
        except (OSError, KeyError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
            continue
    return receipts


def run_research(output, stages=None, final_test=False, max_tasks=None, workers=1):
    """Resume verified tasks; only independent training subprocesses share the GPU."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    if not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 to 16")
    output = Path(output).resolve()
    plan = read_json(output / "research_manifest.json")
    _validate_contract(plan, verify_content=True)
    lock = output / "execution.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Execution lock exists; verify no driver is running before removing it") from error
    os.write(lock_fd, f"{os.getpid()}\n".encode())
    os.close(lock_fd)
    active = {}
    try:
        receipts = verified_tasks(plan, output)
        gate_path = output / "final_test_gate.json"
        if gate_path.is_file():
            gate = read_json(gate_path)
            training_hashes = {name: fingerprint(receipts[name]) for name in plan["training_tasks"]
                               if name in receipts}
            if (gate.get("contract_hash") != plan["contract_hash"]
                    or len(training_hashes) != len(plan["training_tasks"])
                    or gate.get("training_receipt_hashes") != training_hashes):
                raise RuntimeError("Existing final_test_gate.json disagrees with the frozen contract or "
                                   "current verified training receipts; preserve/archive the old gate "
                                   "and explicitly revalidate before declaring a fresh final test gate")
        status_path = output / "status.json"
        status = read_json(status_path)
        status["training_workers"] = workers
        stages = set(stages or [t["stage"] for t in plan["tasks"]])
        unknown = stages - {t["stage"] for t in plan["tasks"]}
        if unknown:
            raise ValueError(f"Unknown research stages: {sorted(unknown)}")
        count = launched = 0

        def start_task(task, pool):
            tid = task["id"]
            destination = Path(task["output"])
            command = list(task["command"])
            previous = status["tasks"].get(tid, {})
            attempt = len(previous.get("attempts", [])) + 1
            if destination.exists() and any(destination.iterdir()):
                old_receipt = output / "receipts" / (tid + ".json")
                resumable = False
                if (task["kind"] == "train" and not old_receipt.exists()
                        and (destination / "last.pt").is_file()):
                    resumable = (destination / "best.pt").is_file()
                    if not resumable:
                        import torch
                        try:
                            header = torch.load(destination / "last.pt", map_location="cpu", weights_only=True)
                            resumable = isinstance(header, dict) and header.get("stale_epochs") == 0
                        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
                            pass
                if resumable:
                    command += ["--resume", str(destination / "last.pt")]
                else:
                    name = f"{tid.replace('/', '__')}__attempt{attempt}__{time.time_ns()}"
                    quarantine = output / "quarantine" / name
                    quarantine.parent.mkdir(exist_ok=True)
                    destination.rename(quarantine)
            log = output / "logs" / f"{tid.replace('/', '__')}__attempt{attempt}.log"
            log.parent.mkdir(exist_ok=True)
            record = {"attempt": attempt, "started_at": _utc(), "command": command,
                      "log": str(log), "state": "running",
                      "training_worker_limit": workers if task["kind"] == "train" else 0}
            status["tasks"][tid] = {"state": "running",
                                    "attempts": previous.get("attempts", []) + [record]}
            write_json(status_path, status)
            print(f"[{tid}] {shlex.join(command)}\nlog: {log}", flush=True)
            start = time.monotonic()
            handle = log.open("w")
            handle.write(shlex.join(command) + "\n")
            handle.flush()
            try:
                process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                           cwd=plan["contract"]["project"])
            except BaseException as error:
                handle.close()
                record.update(state="failed", ended_at=_utc(), elapsed_seconds=0,
                              error=f"{type(error).__name__}: {error}")
                status["tasks"][tid]["state"] = "failed"
                write_json(status_path, status)
                raise
            future = pool.submit(process.wait)
            active[future] = (task, record, start, process, handle)

        def finish_task(future):
            nonlocal count
            task, record, start, process, handle = active.pop(future)
            tid, destination = task["id"], Path(task["output"])
            try:
                returncode = future.result()
                handle.close()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, record["command"])
                if task["kind"] == "doctor":
                    write_json(destination / "doctor_success.json",
                               {"checked_at": _utc(), "command": record["command"]})
                artifacts = _artifacts(task)
                receipt = {"contract_hash": plan["contract_hash"], "task_hash": fingerprint(task),
                           "inputs": _input_hashes(task, receipts), "artifacts": artifacts,
                           "completed_at": _utc(), "elapsed_seconds": time.monotonic() - start,
                           "training_worker_limit": workers if task["kind"] == "train" else 0}
                write_json(output / "receipts" / (tid + ".json"), receipt)
                receipts[tid] = receipt
                record.update(state="complete", ended_at=_utc(),
                              elapsed_seconds=receipt["elapsed_seconds"])
                status["tasks"][tid]["state"] = "complete"
                count += 1
            except BaseException as error:
                handle.close()
                record.update(state="failed", ended_at=_utc(),
                              elapsed_seconds=time.monotonic() - start,
                              error=f"{type(error).__name__}: {error}")
                status["tasks"][tid]["state"] = "failed"
                write_json(status_path, status)
                raise
            write_json(status_path, status)

        def drain(one=False):
            while active:
                completed, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in completed:
                    finish_task(future)
                if one:
                    break

        def abort_active(error):
            # Terminate only subprocesses owned by this invocation. Each preserves last.pt.
            for task, record, start, process, handle in active.values():
                if process.poll() is None:
                    process.terminate()
            for task, record, start, process, handle in active.values():
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                handle.close()
                record.update(state="failed", ended_at=_utc(),
                              elapsed_seconds=time.monotonic() - start,
                              error=f"Scheduler interrupted after {type(error).__name__}: {error}")
                status["tasks"][task["id"]]["state"] = "failed"
            active.clear()
            write_json(status_path, status)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                for task in plan["tasks"]:
                    tid = task["id"]
                    if task["stage"] not in stages or tid in receipts:
                        continue
                    if max_tasks is not None and launched >= max_tasks:
                        break
                    _validate_contract(plan)
                    # No evaluation, preflight, decoded video or timing overlaps training.
                    if task["kind"] != "train":
                        drain()
                    elif len(active) >= workers:
                        drain(one=True)
                    if any(dep not in receipts for dep in task["dependencies"]):
                        raise RuntimeError(f"Incomplete dependency for {tid}; execute preceding stages")
                    if task.get("split") == "test":
                        if not final_test:
                            raise RuntimeError("Final test execution requires --final-test after validation protocol is frozen")
                        missing = [name for name in plan["training_tasks"] if name not in receipts]
                        if missing:
                            raise RuntimeError(f"Train all frozen core configurations before final test ({len(missing)} remain)")
                        if not (output / "final_test_gate.json").is_file():
                            write_json(output / "final_test_gate.json", {
                                "opened_at": _utc(), "contract_hash": plan["contract_hash"],
                                "training_receipt_hashes": {
                                    name: fingerprint(receipts[name]) for name in plan["training_tasks"]}})
                    start_task(task, pool)
                    launched += 1
                    if task["kind"] != "train":
                        drain()
                drain()
            except BaseException as error:
                abort_active(error)
                raise
        return {"verified_complete": len(receipts), "total_tasks": len(plan["tasks"]),
                "executed_now": count, "training_workers": workers}
    finally:
        lock.unlink(missing_ok=True)


def research_status(output):
    output = Path(output).resolve()
    plan = read_json(output / "research_manifest.json")
    _validate_contract(plan)
    receipts = verified_tasks(plan, output)
    counts = {}
    for task in plan["tasks"]:
        row = counts.setdefault(task["stage"], {"total": 0, "verified_complete": 0, "elapsed_seconds": 0})
        row["total"] += 1
        if task["id"] in receipts:
            row["verified_complete"] += 1
            row["elapsed_seconds"] += receipts[task["id"]]["elapsed_seconds"]
    return {"contract_hash": plan["contract_hash"], "stages": counts,
            "verified_complete": len(receipts), "total_tasks": len(plan["tasks"]),
            "deferred": plan["deferred"], "stretch": plan["stretch"]}
