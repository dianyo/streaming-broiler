#!/usr/bin/env python3
"""Create and verify a self-describing ZIP archive of paper evidence.

The default bundle contains every run and artifact, including training checkpoints
and saved predictions, but does not dereference links into the feature cache or raw
dataset. Those large inputs can be included explicitly when a fully self-contained
compute archive is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


PROJECT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = "streaming-broiler"
MANIFEST_NAME = f"{BUNDLE_ROOT}/PAPER_BUNDLE_MANIFEST.json"
README_NAME = f"{BUNDLE_ROOT}/PAPER_BUNDLE_README.txt"
BUFFER_SIZE = 8 * 1024 * 1024

SOURCE_DIRECTORIES = ("configs", "docs", "environments", "scripts", "src", "tests")
SOURCE_FILES = (
    ".dockerignore",
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "streaming_broiler_behavior_project_plan.txt",
)
IGNORED_DIRECTORIES = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "mpl-cache",
    "quarantine",
}
IGNORED_FILES = {".DS_Store", "execution.lock", "driver.lock"}
ALREADY_COMPRESSED = {
    ".bz2", ".engine", ".gif", ".gz", ".jpeg", ".jpg", ".mp4", ".npz",
    ".onnx", ".pdf", ".png", ".pt", ".pth", ".tar", ".tgz", ".webp",
    ".xz", ".zip", ".zst",
}

RESEARCH_ARTIFACTS = {
    "train": ("best.pt", "last.pt", "history.json", "training_summary.json", "run.json"),
    "evaluate": ("evaluation.json",),
    "analyze": ("analysis.json",),
    "benchmark": ("benchmark.json",),
    "infer-video": ("live_profile.json",),
    "report": ("report_manifest.json", "table2_quality.csv", "table5_per_class.csv", "table3_streaming.csv"),
    "audit": ("dataset_statistics.json",),
    "doctor": ("doctor_success.json",),
    "check-kernels": ("kernel_parity.json",),
    "compare-predictions": ("comparison.json",),
}

POSTTRAIN_TABLES = (
    "summary.json",
    "runs.csv",
    "summary.csv",
    "per_class.csv",
    "transitions.csv",
    "error_sequences.csv",
    "occlusion_events.csv",
    "occlusion_subsets.csv",
    "long_tail.csv",
    "quality_comparison.png",
)


@dataclass(frozen=True)
class Item:
    source: Path
    archive_name: str
    kind: str
    size: int
    mode: int
    mtime_ns: int
    link_target: str | None = None

    @property
    def signature(self):
        return self.kind, self.size, self.mode, self.mtime_ns, self.link_target


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ignored(path: Path):
    return (
        path.name in IGNORED_FILES
        or path.name.endswith((".tmp", ".partial"))
        or any(part in IGNORED_DIRECTORIES for part in path.parts)
    )


def logical_archive_name(prefix: str, relative: Path | str):
    parts = PurePosixPath(prefix).parts + PurePosixPath(str(relative)).parts
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe archive path: {prefix}/{relative}")
    return str(PurePosixPath(*parts))


def item_for(path: Path, archive_name: str):
    value = path.lstat()
    mode = stat.S_IMODE(value.st_mode)
    if stat.S_ISLNK(value.st_mode):
        target = os.readlink(path)
        return Item(path, archive_name, "symlink", len(os.fsencode(target)), mode,
                    value.st_mtime_ns, target)
    if stat.S_ISREG(value.st_mode):
        return Item(path, archive_name, "file", value.st_size, mode, value.st_mtime_ns)
    return None


def walk_root(source: Path, archive_prefix: str):
    """Walk one logical root without following symlinks below that root."""
    if not source.exists() and not source.is_symlink():
        return []
    if source.is_file() or source.is_symlink():
        item = item_for(source, archive_prefix)
        return [item] if item is not None else []

    items = []
    stack = [(source, Path())]
    while stack:
        directory, relative = stack.pop()
        children = sorted(os.scandir(directory), key=lambda entry: entry.name, reverse=True)
        for entry in children:
            child = Path(entry.path)
            child_relative = relative / entry.name
            if ignored(child_relative):
                continue
            archive_name = logical_archive_name(archive_prefix, child_relative)
            if entry.is_dir(follow_symlinks=False):
                stack.append((child, child_relative))
                continue
            item = item_for(child, archive_name)
            if item is not None:
                items.append(item)
    return items


def data_metadata(project: Path):
    root = project / "data/research_features_local_fp32"
    names = ("manifest.json", "label_schema.json", "filtering_report.json")
    paths = [project / "data/README.md"]
    paths.extend(root / name for name in names)
    return [path for path in paths if path.is_file()]


def selected_roots(project: Path, include_features=False, include_raw_data=False,
                   include_encoder_weights=False, extra_paths=()):
    roots = []
    for name in SOURCE_DIRECTORIES:
        roots.append((project / name, f"{BUNDLE_ROOT}/{name}"))
    for name in SOURCE_FILES:
        roots.append((project / name, f"{BUNDLE_ROOT}/{name}"))
    # Resolve only the root-level mounts. Links found below them remain links.
    for name in ("runs", "artifacts"):
        logical = project / name
        if logical.exists():
            roots.append((logical.resolve(), f"{BUNDLE_ROOT}/{name}"))
    for path in data_metadata(project):
        relative = path.relative_to(project)
        roots.append((path, logical_archive_name(BUNDLE_ROOT, relative)))
    if include_features:
        path = project / "data/research_features_local_fp32"
        roots.append((path.resolve(), f"{BUNDLE_ROOT}/data/research_features_local_fp32"))
    if include_raw_data:
        path = project / "data/remote"
        if path.exists():
            roots.append((path.resolve(), f"{BUNDLE_ROOT}/data/remote"))
    if include_encoder_weights:
        path = project / "checkpoints"
        if path.exists():
            roots.append((path.resolve(), f"{BUNDLE_ROOT}/checkpoints"))
    for raw in extra_paths:
        path = Path(raw).expanduser().resolve()
        if not path.exists() and not path.is_symlink():
            raise FileNotFoundError(f"Extra archive path does not exist: {path}")
        roots.append((path, f"{BUNDLE_ROOT}/extra/{path.name}"))
    return roots


def collect_items(roots):
    by_name = {}
    for source, prefix in roots:
        for item in walk_root(source, prefix):
            previous = by_name.get(item.archive_name)
            if previous is not None and previous.source != item.source:
                raise ValueError(
                    f"Two inputs map to {item.archive_name}: {previous.source} and {item.source}"
                )
            by_name[item.archive_name] = item
    return [by_name[name] for name in sorted(by_name)]


def display_path(path: Path, project: Path):
    logical_mounts = ((project / "runs").resolve(), "runs"), ((project / "artifacts").resolve(), "artifacts")
    resolved = path.resolve(strict=False)
    for root, label in logical_mounts:
        try:
            return str(Path(label) / resolved.relative_to(root))
        except ValueError:
            pass
    try:
        return str(path.relative_to(project))
    except ValueError:
        return str(path)


def current_validation_output(overnight: Path):
    """Return the validation analysis directory used by the completed paper run."""
    preferred = (overnight / "posttrain_val_bs32", overnight / "posttrain_val")
    for path in preferred:
        if (path / "posttrain_plan.json").is_file() and (path / "summary.json").is_file():
            return path
    candidates = sorted(
        path for path in overnight.glob("posttrain_val*")
        if (path / "posttrain_plan.json").is_file()
    )
    return candidates[-1] if candidates else preferred[0]


def expected_outputs(project: Path, scope="current-paper"):
    """Inventory outputs required by the current paper or the broader legacy plan."""
    if scope not in {"current-paper", "legacy-all"}:
        raise ValueError(f"Unknown expected-output scope: {scope}")
    expected = []

    def add(path, purpose, origin):
        path = Path(path)
        expected.append({
            "path": display_path(path, project),
            "purpose": purpose,
            "origin": origin,
            "present_at_archive_time": path.exists(),
        })

    overnight = project / "runs/overnight_capacity"
    sweep_plan = overnight / "sweep_plan.json"
    add(sweep_plan, "frozen overnight experiment plan", "run_overnight_sweep.py")
    add(overnight / "sweep_status.json", "overnight completion status", "run_overnight_sweep.py")
    add(overnight / "summary.json", "overnight training summary", "run_overnight_sweep.py")
    add(overnight / "summary.csv", "overnight training table", "run_overnight_sweep.py")
    if sweep_plan.is_file():
        plan = json.loads(sweep_plan.read_text())
        for run in plan.get("runs", []):
            fit = Path(run["fit"])
            for name in ("best.pt", "last.pt", "history.json", "training_summary.json", "run.json"):
                add(fit / name, f"overnight {run['name']} seed {run['seed']} training artifact",
                    "poultry.training")
    validation = current_validation_output(overnight)
    for directory, split, plan_name in (
        (validation, "validation", "posttrain_plan.json"),
        (overnight / "posttrain_test_batch", "held-out test", "batch_plan.json"),
    ):
        add(directory / plan_name, f"frozen {split} analysis selection", "analyze_overnight_sweep.py")
        for name in POSTTRAIN_TABLES:
            add(directory / name, f"overnight {split} paper output", "analyze_overnight_sweep.py")

    for model in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
        root = project / "runs/manual" / model
        for name in ("best.pt", "last.pt", "history.json", "training_summary.json", "run.json"):
            add(root / "fit" / name, f"manual {model} training artifact", "poultry.training")
        add(root / "test/evaluation.json", f"manual {model} held-out evaluation", "poultry.evaluation")

    common = project / "artifacts/research/common_five_model_test"
    for name in POSTTRAIN_TABLES:
        add(common / name, "Frame plus four temporal-model comparison", "assemble_common_comparison.py")

    fixed = (
        (project / "runs/tracking/research_proof.json", "tracking metrics and provenance", "run_tracking_experiments.py"),
        (project / "artifacts/research/error_review_30/review_manifest.json", "expanded qualitative evidence manifest", "review_error_cases.py"),
        (project / "artifacts/research/error_review_30/case_catalog.csv", "expanded qualitative case index", "review_error_cases.py"),
        (project / "artifacts/research/error_review_30/case_catalog.md", "human-readable expanded qualitative case index", "review_error_cases.py"),
        (project / "artifacts/research/error_review_30_ingredients.zip", "portable expanded qualitative ingredients", "review_error_cases.py plus ZIP packaging"),
        (project / "artifacts/data_investigation/investigation.json", "dataset statistics", "investigate_dataset.py"),
        (project / "artifacts/data_investigation/report.md", "dataset investigation report", "investigate_dataset.py"),
        (project / "artifacts/dataset_pipeline_illustrations.zip", "LaTeX-ready dataset illustration ingredients", "illustrate_dataset_pipeline.py"),
        (project / "artifacts/paper_training_trajectories.zip", "portable training trajectories", "archive_training_trajectories.py"),
    )
    for path, purpose, origin in fixed:
        add(path, purpose, origin)

    if scope == "legacy-all":
        research = project / "runs/research"
        research_plan = research / "research_manifest.json"
        add(research_plan, "frozen full legacy research contract", "poultry.experiments")
        if research_plan.is_file():
            plan = json.loads(research_plan.read_text())
            for task in plan.get("tasks", []):
                for name in RESEARCH_ARTIFACTS.get(task.get("kind"), ()):
                    add(
                        Path(task["output"]) / name,
                        f"legacy research task {task['id']}",
                        "poultry.experiments",
                    )
        for path, purpose, origin in (
            (project / "artifacts/research/operations/operations_manifest.json", "operation-count evidence", "profile_operations.py"),
            (project / "artifacts/research/report/report_manifest.json", "rendered research report", "write_research_report.py (conventional output)"),
            (project / "artifacts/paper", "legacy paper tables and plots", "run_paper.sh"),
        ):
            add(path, purpose, origin)
    return expected


def git_capture(project: Path, *args):
    try:
        result = subprocess.run(
            ["git", *args], cwd=project, check=False, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=30,
        )
        return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return f"Unable to run git {' '.join(args)}: {error}\n".encode()


def zip_datetime(mtime_ns):
    timestamp = max(mtime_ns / 1_000_000_000, 315532800)  # ZIP starts at 1980-01-01.
    return time.localtime(timestamp)[:6]


def compression_for(item: Item):
    return zipfile.ZIP_STORED if item.source.suffix.lower() in ALREADY_COMPRESSED else zipfile.ZIP_DEFLATED


def current_signature(item: Item):
    current = item_for(item.source, item.archive_name)
    return current.signature if current is not None else None


def write_item(archive: zipfile.ZipFile, item: Item):
    if current_signature(item) != item.signature:
        raise RuntimeError(f"Input changed before it was archived: {item.source}")
    info = zipfile.ZipInfo(item.archive_name, zip_datetime(item.mtime_ns))
    info.create_system = 3
    digest = hashlib.sha256()
    if item.kind == "symlink":
        payload = os.fsencode(item.link_target or "")
        info.external_attr = (stat.S_IFLNK | item.mode) << 16
        info.compress_type = zipfile.ZIP_STORED
        archive.writestr(info, payload)
        digest.update(payload)
    else:
        info.external_attr = (stat.S_IFREG | item.mode) << 16
        info.compress_type = compression_for(item)
        with item.source.open("rb") as source, archive.open(info, "w", force_zip64=True) as destination:
            before = os.fstat(source.fileno())
            while chunk := source.read(BUFFER_SIZE):
                destination.write(chunk)
                digest.update(chunk)
            after = os.fstat(source.fileno())
        signature = ("file", after.st_size, stat.S_IMODE(after.st_mode), after.st_mtime_ns, None)
        if signature != item.signature or before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise RuntimeError(f"Input changed while it was archived: {item.source}")
    return {
        "archive_path": item.archive_name,
        "logical_source": item.archive_name.removeprefix(f"{BUNDLE_ROOT}/"),
        "kind": item.kind,
        "size": item.size,
        "sha256": digest.hexdigest(),
        **({"link_target": item.link_target} if item.kind == "symlink" else {}),
    }


def write_generated(archive, name, payload, mode=0o644):
    info = zipfile.ZipInfo(name, zip_datetime(time.time_ns()))
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, payload)
    return {
        "archive_path": name,
        "logical_source": "generated during archiving",
        "kind": "generated",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def selection_snapshot(items):
    return {item.archive_name: item.signature for item in items}


def human_bytes(value):
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024


def archive_readme(include_features, include_raw_data, include_encoder_weights):
    optional = (
        f"Feature cache included: {include_features}\n"
        f"Raw dataset included: {include_raw_data}\n"
        f"External encoder weights included: {include_encoder_weights}\n"
    )
    return (
        "Streaming Broiler paper evidence bundle\n"
        "=======================================\n\n"
        "This archive preserves paper-facing runs, predictions, checkpoints, plots, logs,\n"
        "frozen plans, source, configurations, documentation, and provenance. Symlinks are\n"
        "stored as Unix symlinks and are never silently dereferenced. Extract on a filesystem\n"
        "that supports symlinks. PAPER_BUNDLE_MANIFEST.json contains SHA256 checksums and an\n"
        "inventory of declared outputs that were still missing when the bundle was created.\n\n"
        + optional
        + "\nVerify before deleting the GPU instance:\n"
        "  python scripts/archive_paper_bundle.py --verify /path/to/bundle.zip\n"
    ).encode()


def create_bundle(project: Path, output: Path, *, include_features=False,
                  include_raw_data=False, include_encoder_weights=False,
                  extra_paths=(), expected_scope="current-paper", dry_run=False):
    project = project.resolve()
    output = output.expanduser().resolve()
    roots = selected_roots(project, include_features, include_raw_data,
                           include_encoder_weights, extra_paths)
    for source, _ in roots:
        if source == output or source in output.parents:
            raise ValueError(f"Archive output cannot contain one of its inputs: {output}")
    items = collect_items(roots)
    snapshot = selection_snapshot(items)
    expected = expected_outputs(project, expected_scope)
    missing = [row for row in expected if not row["present_at_archive_time"]]
    totals = {
        "entries": len(items),
        "regular_files": sum(item.kind == "file" for item in items),
        "symlinks": sum(item.kind == "symlink" for item in items),
        "uncompressed_bytes": sum(item.size for item in items),
    }
    print(json.dumps({
        "output": str(output),
        **totals,
        "uncompressed_human": human_bytes(totals["uncompressed_bytes"]),
        "declared_outputs_present": len(expected) - len(missing),
        "declared_outputs_missing": len(missing),
        "dry_run": dry_run,
    }, indent=2), flush=True)
    if dry_run:
        if missing:
            print("\nNot generated yet (recorded in the eventual manifest):")
            for row in missing[:30]:
                print(f"  {row['path']}  [{row['purpose']}]")
            if len(missing) > 30:
                print(f"  ... and {len(missing) - 30} more")
        return {"output": str(output), **totals, "missing": len(missing)}

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free
    if free < totals["uncompressed_bytes"]:
        print(
            f"Warning: destination has {human_bytes(free)} free for "
            f"{human_bytes(totals['uncompressed_bytes'])} uncompressed input; ZIP compression may suffice.",
            file=sys.stderr,
            flush=True,
        )
    temporary = output.with_name(f".{output.name}.partial-{uuid.uuid4().hex}")
    records = []
    copied = 0
    try:
        with zipfile.ZipFile(temporary, "x", allowZip64=True, compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6) as archive:
            for index, item in enumerate(items, 1):
                records.append(write_item(archive, item))
                copied += item.size
                if index % 1000 == 0 or index == len(items):
                    print(
                        f"Archived {index}/{len(items)} entries ({human_bytes(copied)} read)",
                        flush=True,
                    )
            records.append(write_generated(
                archive, README_NAME,
                archive_readme(include_features, include_raw_data, include_encoder_weights),
            ))
            records.append(write_generated(
                archive, f"{BUNDLE_ROOT}/GIT_STATUS.txt",
                git_capture(project, "status", "--short", "--branch"),
            ))
            records.append(write_generated(
                archive, f"{BUNDLE_ROOT}/UNCOMMITTED_CHANGES.patch",
                git_capture(project, "diff", "--binary", "HEAD", "--", "."),
            ))
            # Catch additions, removals, and edits that happened after enumeration.
            final_items = collect_items(roots)
            if selection_snapshot(final_items) != snapshot:
                raise RuntimeError(
                    "Archive inputs changed while the bundle was being written; stop active jobs and rerun"
                )
            manifest = {
                "format_version": 2,
                "created_at": utc_now(),
                "scope": "paper evidence and resumable experiment outputs",
                "project": str(project),
                "archive_root": BUNDLE_ROOT,
                "options": {
                    "expected_scope": expected_scope,
                    "include_features": include_features,
                    "include_raw_data": include_raw_data,
                    "include_encoder_weights": include_encoder_weights,
                    "extra_paths": [str(Path(path).expanduser().resolve()) for path in extra_paths],
                },
                "totals": {**totals, "manifested_entries": len(records)},
                "files": sorted(records, key=lambda row: row["archive_path"]),
                "expected_outputs": expected,
                "missing_expected_outputs": [row for row in expected if not row["present_at_archive_time"]],
                "notes": [
                    "Missing expected outputs are informational because some experiment stages may not have run yet.",
                    "The feature cache, raw dataset, and external encoder weights are excluded unless their options are enabled.",
                    "Training checkpoints and saved prediction files under runs are included by default.",
                    "Symlinks are archived as links and are not dereferenced.",
                ],
            }
            archive.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
            archive.comment = b"Streaming Broiler paper evidence bundle; verify with scripts/archive_paper_bundle.py"
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    result = {
        "archive": str(output),
        "archive_bytes": output.stat().st_size,
        "archive_human": human_bytes(output.stat().st_size),
        **totals,
        "missing_expected_outputs": len(missing),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def verify_bundle(path: Path):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if MANIFEST_NAME not in names:
            raise ValueError(f"Archive has no {MANIFEST_NAME}")
        manifest = json.loads(archive.read(MANIFEST_NAME))
        records = manifest.get("files", [])
        if len({row["archive_path"] for row in records}) != len(records):
            raise ValueError("Manifest contains duplicate archive paths")
        checked_bytes = 0
        for index, row in enumerate(records, 1):
            name = row["archive_path"]
            if name not in names:
                raise ValueError(f"Manifest entry is absent from ZIP: {name}")
            digest = hashlib.sha256()
            size = 0
            with archive.open(name) as source:
                while chunk := source.read(BUFFER_SIZE):
                    digest.update(chunk)
                    size += len(chunk)
            if size != row["size"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum or size mismatch: {name}")
            checked_bytes += size
            if index % 1000 == 0 or index == len(records):
                print(f"Verified {index}/{len(records)} entries ({human_bytes(checked_bytes)} read)", flush=True)
        # Reading each member to EOF above also validates its ZIP CRC. The manifest
        # itself was read before the loop, so a second full testzip() pass is unnecessary.
    result = {
        "archive": str(path),
        "verified": True,
        "entries": len(records),
        "checked_bytes": checked_bytes,
        "missing_expected_outputs_at_creation": len(manifest.get("missing_expected_outputs", [])),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    action = value.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="New .zip destination (never overwritten)")
    action.add_argument("--verify", type=Path, help="Verify every manifested SHA256 and ZIP CRC")
    value.add_argument("--project", type=Path, default=PROJECT)
    value.add_argument(
        "--expected-scope", choices=("current-paper", "legacy-all"), default="current-paper",
        help="Outputs treated as required in the manifest (default: completed current paper scope)",
    )
    value.add_argument("--dry-run", action="store_true", help="Inventory files and missing outputs only")
    value.add_argument("--include-features", action="store_true", help="Include the full FP32 feature cache")
    value.add_argument("--include-raw-data", action="store_true", help="Include the full mounted data tree")
    value.add_argument(
        "--include-encoder-weights", action="store_true",
        help="Include external visual-encoder weights (trained temporal checkpoints are always included)",
    )
    value.add_argument(
        "--extra-path", action="append", default=[],
        help="Additional file/directory to store under streaming-broiler/extra (repeatable)",
    )
    return value


def main():
    args = parser().parse_args()
    if args.verify:
        if args.dry_run or args.include_features or args.include_raw_data or args.include_encoder_weights or args.extra_path:
            raise ValueError("Creation options cannot be combined with --verify")
        verify_bundle(args.verify)
        return
    create_bundle(
        args.project,
        args.output,
        include_features=args.include_features,
        include_raw_data=args.include_raw_data,
        include_encoder_weights=args.include_encoder_weights,
        extra_paths=args.extra_path,
        expected_scope=args.expected_scope,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
