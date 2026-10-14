#!/usr/bin/env python3
"""Build a verified offline seed-0 deployment bundle; Jetson measurements remain TODO."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import shutil
import shlex
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch

from poultry.common import digest, fingerprint, load_config, read_json, write_json
from poultry.data.store import load_manifest, verify_feature_contract
from poultry.evaluation.inference import load_checkpoint, predict_sequence
from poultry.experiments import _digest_input, _validate_contract, verified_tasks

FAMILIES = ("frame", "tcn", "transformer", "mamba2", "gated_delta")
SEED = 0  # Prespecified; never rank seeds or architectures by test score.


TARGET_CHECKER = r'''#!/usr/bin/env python3
"""Offline file verification, fixed-feature parity, and measured temporal-head profiling."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source" / "src"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_path(name):
    value = (ROOT / name).resolve()
    if not value.is_relative_to(ROOT):
        raise ValueError("Bundle path escapes its root: " + name)
    return value


def verify_files():
    path = ROOT / "manifest.json"
    if sha256(path) != (ROOT / "manifest.sha256").read_text().strip():
        raise ValueError("Deployment manifest SHA256 mismatch")
    manifest = json.loads(path.read_text())
    for name, record in manifest["files"].items():
        path = checked_path(name)
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError("Deployment file SHA256 mismatch: " + name)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hashes-only", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--family")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path)
    p.add_argument("--hardware-label")
    p.add_argument("--lengths", nargs="+", type=int, default=[100, 1000, 10000, 100000])
    p.add_argument("--tolerance", type=float)
    args = p.parse_args()
    manifest = verify_files()
    if args.hashes_only:
        print(json.dumps({"files_verified": len(manifest["files"]), "jetson": "TODO"}))
        return
    import numpy as np
    import torch
    from poultry.common import fingerprint, read_json, write_json
    from poultry.evaluation.inference import load_checkpoint, predict_sequence
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        # Match the bundled encoder/evaluation/benchmark legacy API; avoid mixing APIs.
        for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
            if hasattr(backend, "allow_tf32"):
                backend.allow_tf32 = False
            elif hasattr(backend, "fp32_precision"):
                backend.fp32_precision = "ieee"
    if args.benchmark:
        if not args.family or not args.output or not args.hardware_label:
            p.error("--benchmark requires --family, --output and --hardware-label")
        if args.family not in manifest["models"]:
            p.error("Unknown packaged family")
        from poultry.deployment.benchmark import benchmark
        model, checkpoint = load_checkpoint(checked_path(manifest["models"][args.family]["checkpoint"]),
                                            device, backend="reference")
        pools = []
        for row in manifest["samples"]:
            with np.load(checked_path(row["file"]), allow_pickle=False) as sample:
                pools.append(sample["features"])
        benchmark(model, checkpoint["input_dim"], manifest["sample_fps"], args.lengths,
                  args.output, protocol={"mode": "stream"}, feature_pool=np.concatenate(pools),
                  hardware_label=args.hardware_label)
        return
    tolerance = args.tolerance if args.tolerance is not None else manifest["parity_tolerance"]
    if not np.isfinite(tolerance) or tolerance < 0:
        p.error("Tolerance must be finite and nonnegative")
    rows = []
    for family, model_record in manifest["models"].items():
        model, checkpoint = load_checkpoint(checked_path(model_record["checkpoint"]), device,
                                            backend="reference")
        if (checkpoint["feature_contract_hash"] != manifest["feature_contract_hash"]
                or checkpoint["label_schema"] != read_json(ROOT / "schema.json")
                or checkpoint["config"]["training"]["seed"] != 0
                or fingerprint(checkpoint["feature_contract"]) != manifest["feature_contract_hash"]):
            raise ValueError("Packaged checkpoint contract mismatch: " + family)
        for sample in manifest["samples"]:
            with np.load(checked_path(sample["file"]), allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            probabilities = predict_sequence(model, arrays, manifest["sample_fps"],
                                             track=sample["sequence_id"])
            with np.load(checked_path(model_record["references"][sample["sequence_id"]]),
                         allow_pickle=False) as expected:
                for head, actual in probabilities.items():
                    target = expected[head]
                    if actual.shape != target.shape or not np.isfinite(actual).all():
                        raise ValueError("Invalid prediction shape/value: " + family)
                    error = float(np.max(np.abs(actual - target)))
                    agreement = float(np.mean(actual.argmax(-1) == target.argmax(-1)))
                    rows.append({"family": family, "sequence_id": sample["sequence_id"],
                                 "head": head, "max_probability_error": error,
                                 "label_agreement": agreement,
                                 "passes": error <= tolerance and agreement == 1.0})
    report = {"scope": "fixed-feature numerical parity; no deployment timing claims",
              "device": str(device), "tolerance": tolerance, "checks": rows,
              "passes": all(row["passes"] for row in rows), "jetson": "TODO until run on target"}
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if not report["passes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''


def equal_tree(original, candidate, path="header"):
    """Exact inference header/tensor equivalence, including dtype and key order."""
    if type(original) is not type(candidate):
        raise ValueError(f"Checkpoint type changed: {path}")
    if torch.is_tensor(original):
        if original.dtype != candidate.dtype or original.shape != candidate.shape or not torch.equal(original, candidate):
            raise ValueError(f"Checkpoint tensor changed: {path}")
    elif isinstance(original, dict):
        if list(original) != list(candidate):
            raise ValueError(f"Checkpoint keys changed: {path}")
        for key in original:
            equal_tree(original[key], candidate[key], f"{path}.{key}")
    elif isinstance(original, (list, tuple)):
        if len(original) != len(candidate):
            raise ValueError(f"Checkpoint length changed: {path}")
        for index, (left, right) in enumerate(zip(original, candidate, strict=True)):
            equal_tree(left, right, f"{path}[{index}]")
    elif original != candidate:
        raise ValueError(f"Checkpoint value changed: {path}")


def selected_receipts(plan, research):
    tasks = {row["id"]: row for row in plan["tasks"]}
    required = {f"main/{family}/seed0/{suffix}" for family in FAMILIES
                for suffix in ("train", "stream/evaluate")}
    closure = set()

    def visit(identifier):
        if identifier in closure:
            return
        if identifier not in tasks:
            raise ValueError(f"Missing prespecified deployment task: {identifier}")
        closure.add(identifier)
        for dependency in tasks[identifier]["dependencies"]:
            visit(dependency)

    for identifier in sorted(required):
        visit(identifier)
    filtered = {**plan, "tasks": [row for row in plan["tasks"] if row["id"] in closure]}
    receipts = verified_tasks(filtered, research)
    missing = closure - receipts.keys()
    if missing:
        raise ValueError(f"Missing or invalid completed training/test receipt: {sorted(missing)}")
    gate = read_json(research / "final_test_gate.json")
    if gate["contract_hash"] != plan["contract_hash"]:
        raise ValueError("Final-test gate contract mismatch")
    for identifier in plan["training_tasks"]:
        recorded = read_json(research / "receipts" / (identifier + ".json"))
        if fingerprint(recorded) != gate["training_receipt_hashes"].get(identifier):
            raise ValueError(f"Final-test training gate changed: {identifier}")
    return tasks, receipts, gate


def choose_samples(rows, count):
    """Evenly spaced sorted test videos, longest track per video; no scores are read."""
    videos = sorted({row["video_stem"] for row in rows if row["split"] == "test"})
    if not videos:
        raise ValueError("No test sample sequences")
    count = min(count, len(videos))
    positions = [0] if count == 1 else [i * (len(videos) - 1) // (count - 1) for i in range(count)]
    return [min((row for row in rows if row["split"] == "test" and row["video_stem"] == videos[index]),
                key=lambda row: (-row["num_frames"], row["sequence_id"])) for index in positions]


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def deterministic_archive(root, destination):
    """Stable bytes: sorted names, fixed timestamps/modes/ownership and gzip header."""
    with Path(destination).open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                           mtime=0, compresslevel=6) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for path in sorted(Path(root).rglob("*")):
                if not path.is_file():
                    continue
                name = "deployment/" + path.relative_to(root).as_posix()
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime, info.uid, info.gid = path.stat().st_size, 0o644, 0, 0, 0
                with path.open("rb") as stream:
                    archive.addfile(info, stream)


def package_deployment(research, output, encoder, weights, max_sequences=3, max_frames=384,
                       max_encoder_bytes=512 * 1024**2, parity_tolerance=1e-3, archive=False):
    research, output, encoder, weights = map(lambda p: Path(p).resolve(), (research, output, encoder, weights))
    if not 1 <= max_sequences <= 8 or not 1 <= max_frames <= 1024:
        raise ValueError("Bound samples to 1–8 sequences and 1–1024 frames each")
    if not np.isfinite(parity_tolerance) or parity_tolerance < 0:
        raise ValueError("Parity tolerance must be finite and nonnegative")
    if output.exists():
        raise FileExistsError(f"Choose a fresh deployment directory: {output}")
    archive_path = Path(str(output) + ".tar.gz")
    if archive and archive_path.exists():
        raise FileExistsError(archive_path)
    plan = read_json(research / "research_manifest.json")
    _validate_contract(plan)
    tasks, receipts, gate = selected_receipts(plan, research)
    contract = plan["contract"]
    project, features = Path(contract["project"]), Path(contract["features"])
    manifest, schema = load_manifest(features), read_json(features / "label_schema.json")
    feature_hash = verify_feature_contract(features, manifest)
    if feature_hash != contract["feature_contract_hash"]:
        raise ValueError("Frozen feature contract mismatch")
    resolved_encoder = load_config(encoder)
    if resolved_encoder != manifest["feature_contract"]["encoder"]:
        raise ValueError("Encoder config differs from frozen features")
    for path in (encoder, weights):
        if _digest_input(path) != contract["end_to_end_inputs"].get(str(path)):
            raise ValueError(f"Encoder input differs from frozen research: {path}")
    weight_files = [weights] if weights.is_file() else sorted(
        path for path in weights.rglob("*") if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(weights).parts))
    if sum(path.stat().st_size for path in weight_files) > max_encoder_bytes:
        raise ValueError("Local encoder exceeds the declared packaging byte budget")
    weight_hash = fingerprint({str(path.relative_to(weights) if weights.is_dir() else path.name): digest(path)
                               for path in weight_files})
    if weight_hash != manifest["feature_contract"]["weights_sha256"]:
        raise ValueError("Encoder weights differ from frozen feature contract")
    if max_sequences * max_frames * resolved_encoder["feature_dim"] * 4 > 64 * 1024**2:
        raise ValueError("Fixed-feature sample exceeds 64 MiB budget")
    selected = choose_samples(manifest["sequences"], max_sequences)
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".deployment-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        write_json(stage / "schema.json", schema)
        write_json(stage / "feature_contract.json", manifest["feature_contract"])
        write_json(stage / "encoder" / "config.json", resolved_encoder)
        for path in weight_files:
            relative = path.relative_to(weights) if weights.is_dir() else Path(path.name)
            copy_file(path, stage / "encoder" / "weights" / relative)
        packed_weights = "encoder/weights" + ("" if weights.is_dir() else "/" + weights.name)
        for name, checksum in contract["source"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or digest(project / path) != checksum:
                raise ValueError(f"Frozen source mismatch: {name}")
            copy_file(project / path, stage / "source" / path)
        copy_file(project / "scripts" / "record_power.py", stage / "source" / "scripts" / "record_power.py")
        copy_file(Path(__file__).resolve(), stage / "source" / "scripts" / "package_deployment.py")
        copy_file(research / "research_manifest.json", stage / "research" / "research_manifest.json")
        copy_file(features / "manifest.json", stage / "research" / "original_feature_manifest.json")
        write_json(stage / "research" / "final_test_gate.json", gate)
        for name, checksum in sorted(contract["config_sha256"].items()):
            path = Path(name)
            if not path.is_relative_to(research):
                raise ValueError("Frozen config is outside the research root")
            if digest(path) != checksum:
                raise ValueError("Frozen config hash changed")
            copy_file(path, stage / "research" / path.relative_to(research))
        for identifier, receipt in sorted(receipts.items()):
            write_json(stage / "research" / "receipts" / (identifier + ".json"), receipt)
        for name in ("primary.freeze.txt", "kernels.freeze.txt", "primary-stack.constraints.txt", "doctor.json"):
            path = project / "artifacts" / "environment" / name
            if path.is_file():
                copy_file(path, stage / "research" / "environment" / name)
        samples, arrays_by_id = [], {}
        for row in selected:
            sid = row["sequence_id"]
            if Path(sid).name != sid or sid in {".", ".."}:
                raise ValueError("Unsafe sequence identifier")
            for key, hash_key in (("sequence_file", "sequence_sha256"), ("feature_file", "feature_sha256")):
                if digest(features / row[key]) != row[hash_key]:
                    raise ValueError(f"Fixed sample source changed: {sid}")
            frames = min(max_frames, row["num_frames"])
            with np.load(features / row["sequence_file"], allow_pickle=False) as source:
                arrays = {name: np.array(source[name][:frames], copy=True) for name in
                          ("labels", "frame_indices", "timestamps", "posture_labels", "crop_valid")}
            pool = np.load(features / row["feature_file"], mmap_mode="r", allow_pickle=False)
            arrays["features"] = np.array(pool[:frames], dtype=np.float32, copy=True)
            if arrays["features"].shape != (frames, resolved_encoder["feature_dim"]):
                raise ValueError("Sample feature shape differs from contract")
            file = f"samples/{sid}.npz"
            (stage / "samples").mkdir(exist_ok=True)
            np.savez(stage / file, **arrays)
            arrays_by_id[sid] = arrays
            samples.append({"sequence_id": sid, "video_stem": row["video_stem"], "file": file,
                            "source_prefix_start": 0, "frames": frames,
                            "source_sequence_sha256": row["sequence_sha256"],
                            "source_feature_sha256": row["feature_sha256"]})
        models = {}
        for family in FAMILIES:
            fit = tasks[f"main/{family}/seed0/train"]
            evaluated = tasks[f"main/{family}/seed0/stream/evaluate"]
            source_path = Path(fit["output"]) / "best.pt"
            original = torch.load(source_path, map_location="cpu", weights_only=True)
            if (original["config"] != fit["config"] or original["config"]["training"]["seed"] != SEED
                    or original["model_config"]["family"] != family
                    or original["model_config"] != fit["config"]["model"]
                    or original["feature_contract_hash"] != feature_hash
                    or original["feature_contract"] != manifest["feature_contract"]
                    or original["label_schema"] != schema
                    or original["input_dim"] != resolved_encoder["feature_dim"]
                    or original["split_hash"] != fingerprint(manifest["split_definition"])):
                raise ValueError(f"Checkpoint header/contract mismatch: {family}")
            pruned = {key: value for key, value in original.items() if key != "optimizer_state"}
            packaged = stage / "models" / f"{family}.pt"
            packaged.parent.mkdir(exist_ok=True)
            torch.save(pruned, packaged)
            restored = torch.load(packaged, map_location="cpu", weights_only=True)
            equal_tree(pruned, restored)
            model, _ = load_checkpoint(packaged, "cpu", backend="reference")
            source_model, _ = load_checkpoint(source_path, "cpu", backend="reference")
            equal_tree(source_model.state_dict(), model.state_dict(), "loaded_model")
            evaluation = read_json(Path(evaluated["output"]) / "evaluation.json")
            if (evaluation["split"] != "test" or evaluation["protocol"] != {"mode": "stream"}
                    or evaluation["selected_epoch"] != original["epoch"]
                    or evaluation["training_config"] != original["config"]["training"]):
                raise ValueError(f"Selected checkpoint disagrees with test receipt: {family}")
            prediction_rows = {row["sequence_id"]: row for row in evaluation["sequences"]}
            references, checks = {}, []
            for sample in samples:
                sid, arrays = sample["sequence_id"], arrays_by_id[sample["sequence_id"]]
                probabilities = predict_sequence(model, arrays, manifest["sample_fps"], track=sid)
                prediction = Path(evaluated["output"]) / prediction_rows[sid]["prediction_file"]
                with np.load(prediction, allow_pickle=False) as desktop:
                    if not np.array_equal(desktop["frame_indices"][:sample["frames"]], arrays["frame_indices"]):
                        raise ValueError("Receipted prediction sample alignment changed")
                    for head, values in probabilities.items():
                        name = "probabilities" if head == "actions" else "posture_probabilities"
                        expected = desktop[name][:sample["frames"]]
                        if values.shape != expected.shape or not np.isfinite(values).all():
                            raise ValueError("Reference predictions have invalid shape/values")
                        error = float(np.max(np.abs(values - expected)))
                        agreement = float(np.mean(values.argmax(-1) == expected.argmax(-1)))
                        if error > parity_tolerance or agreement != 1.0:
                            raise ValueError(f"CPU reference differs from receipted test predictions: {family}/{sid}/{head}")
                        checks.append({"sequence_id": sid, "head": head, "max_probability_error": error,
                                       "label_agreement": agreement, "passed": True})
                relative = f"references/{family}/{sid}.npz"
                (stage / "references" / family).mkdir(parents=True, exist_ok=True)
                np.savez(stage / relative, **probabilities)
                references[sid] = relative
            models[family] = {"checkpoint": f"models/{family}.pt", "seed": SEED,
                              "selected_by": "prespecified seed0; best epoch selected on validation",
                              "original_checkpoint_sha256": digest(source_path),
                              "optimizer_removed": "optimizer_state" in original,
                              "header_state_equivalence_verified": True,
                              "references": references, "desktop_test_parity": checks}
        legal = []
        candidates = [(project, "project"), (project / "third_party" / "big-broiler-dataset", "dataset")]
        if weights.is_dir():
            candidates.append((weights, "encoder"))
        for directory, label in candidates:
            for path in sorted(directory.glob("*")):
                if path.is_file() and (path.name.upper().startswith(("LICENSE", "COPYING", "CITATION"))
                                       or path.suffix.lower() == ".bib"
                                       or (label != "project" and path.name == "README.md")):
                    relative = f"licenses/{label}/{path.name}"
                    copy_file(path, stage / relative)
                    legal.append({"component": label, "file": relative, "source": str(path), "sha256": digest(path)})
        acquisition = weights.parent / (weights.name + ".acquisition.json")
        if acquisition.is_file():
            copy_file(acquisition, stage / "research" / "encoder_acquisition.json")
        (stage / "verify_package.py").write_text(TARGET_CHECKER)
        commands = {"verify_sha256": "python verify_package.py --hashes-only",
                    "cpu_parity": "python verify_package.py --device cpu --output measurements/cpu_parity.json",
                    "device_parity": "python verify_package.py --device cuda --output measurements/device_parity.json",
                    "benchmark": {}, "power": {}}
        for family in FAMILIES:
            common = f"python verify_package.py --benchmark --family {family} --device cuda --hardware-label jetson-orin-nano"
            commands["benchmark"][family] = common + f" --lengths 100 1000 10000 100000 --output measurements/{family}"
            commands["power"][family] = [
                f"PYTHONPATH=source/src python source/scripts/record_power.py --output measurements/{family}_power.jsonl --rail VDD_IN -- "
                + common + f" --lengths 10000 --output measurements/{family}_powered",
                f"PYTHONPATH=source/src python -m poultry attach-power --profile measurements/{family}_powered --samples measurements/{family}_power.jsonl"]
        decoded = tasks.get("end_to_end/frame/seed0")
        if decoded:
            video = decoded["video_stem"]
            commands["end_to_end_requires_original_data"] = {
                family: "PYTHONPATH=source/src python -m poultry infer-video "
                '--data "${JETSON_PREPARED_DATA:?set the original prepared annotation cache}" '
                '--raw-root "${JETSON_RAW_ROOT:?set the original released raw dataset}" '
                f"--checkpoint models/{family}.pt --encoder encoder/config.json "
                f"--weights {shlex.quote(packed_weights)} --video-stem {shlex.quote(video)} "
                f"--device cuda --hardware-label jetson-orin-nano --output measurements/{family}_live"
                for family in FAMILIES}
        write_json(stage / "commands.json", commands)
        (stage / "README.md").write_text(
            "# Offline deployment bundle\n\n"
            "Jetson TODO — explicitly deferred by the user. No on-device correctness, latency, memory, power or energy claims are made.\n\n"
            "All five main families use prespecified seed 0. Epochs were selected using validation; test scores never select a seed or family. "
            "Optimizer state alone was removed after exact header/tensor and loaded-model-state verification; original checkpoint hashes are retained.\n\n"
            "Use an independently prepared JetPack-compatible runtime. This bundle installs no device stack or container. "
            "Ordinary reference recurrences are used; optional training kernels are unnecessary. Verify device API compatibility before timing.\n\n"
            "Run from this directory with offline local encoder loading. The helper imports bundled source automatically:\n\n"
            "```bash\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n"
            "python verify_package.py --hashes-only\n"
            "python verify_package.py --device cpu --output measurements/cpu_parity.json\n"
            "python verify_package.py --device cuda --output measurements/device_parity.json\n```\n\n"
            "Exact per-family latency/FPS, long-stream state/RSS/GPU-memory and measured-power commands are in commands.json. "
            "Run each family in a separate process. Head benchmarks repeat the supplied fixed real-feature pool for scaling, not new accuracy results. "
            "Decode, encoder and detector/tracker compute are excluded. VDD_IN is only valid if that actual total-input rail exists; insufficient rail coverage leaves energy null.\n\n"
            "The fixed sample chooses evenly spaced sorted test videos and their longest tracks, then takes bounded prefixes. "
            "CPU FP32 probabilities passed the aligned frozen desktop-test prediction check at the manifest tolerance. "
            "This is a parity fixture, not a replacement for the full held-out evaluation.\n\n"
            "Encoder configuration and local weights exactly match the frozen feature contract; no precision or encoder substitution is authorized. "
            "Full decode/encoder profiling additionally requires the original prepared annotations and raw videos, which are not bundled.\n\n"
            "Acquired license/citation files are under licenses/ when available; their contents are copied, not inferred. "
            "Original research receipts/configs/source hashes and the feature/schema contracts remain available for review.\n")
        files = {path.relative_to(stage).as_posix(): {"sha256": digest(path), "bytes": path.stat().st_size}
                 for path in sorted(stage.rglob("*")) if path.is_file()}
        bundle = {"format_version": 1, "selection_seed": SEED, "selection_policy": "prespecified seed0, all five main families; no test ranking",
                  "research_manifest_sha256": digest(research / "research_manifest.json"),
                  "research_contract_hash": plan["contract_hash"], "feature_contract_hash": feature_hash,
                  "split_hash": fingerprint(manifest["split_definition"]), "sample_fps": manifest["sample_fps"],
                  "dataset_version": manifest["dataset_version"], "parity_tolerance": parity_tolerance,
                  "reference_backend": "CPU FP32 portable reference; state reset at each source prefix",
                  "packaging_runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                                        "numpy": np.__version__, "machine": platform.machine(), "cpu_threads": 1},
                  "packaging_tool": "source/scripts/package_deployment.py",
                  "sample_policy": "evenly spaced sorted test videos, longest track, bounded prefix; independent of scores",
                  "models": models, "samples": samples, "files": files, "licenses_and_citation": legal,
                  "encoder": {"config": "encoder/config.json", "weights": packed_weights, "weights_sha256": weight_hash},
                  "jetson": {"status": "TODO explicitly deferred by user", "on_device_measurements": False},
                  "payload_bytes": sum(row["bytes"] for row in files.values())}
        write_json(stage / "manifest.json", bundle)
        (stage / "manifest.sha256").write_text(digest(stage / "manifest.json") + "\n")
        os.replace(stage, output)
    if archive:
        archive_temporary = Path(str(archive_path) + ".tmp")
        deterministic_archive(output, archive_temporary)
        archive_temporary.replace(archive_path)
    return output / "manifest.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--max-sequences", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=384)
    p.add_argument("--archive", action="store_true")
    args = p.parse_args()
    path = package_deployment(args.research_root, args.output, args.encoder, args.weights,
                              args.max_sequences, args.max_frames, archive=args.archive)
    print(json.dumps({"manifest": str(path), "sha256": digest(path), "jetson": "TODO"}, indent=2))


if __name__ == "__main__":
    main()
