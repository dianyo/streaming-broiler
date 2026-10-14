#!/usr/bin/env python3
"""Plan or acquire the full dataset with four guarded, resumable range workers."""

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile

try:
    from download_assets import DATASET, safe_extract
except ModuleNotFoundError:
    from scripts.download_assets import DATASET, safe_extract

MIB = 1024 ** 2
GIB = 1024 ** 3
CHUNK_BYTES = 32 * MIB
READ_BYTES = MIB
PREFIX_SAMPLE_BYTES = 256 * 1024


class RangeError(OSError):
    """Remote identity or response could not be verified."""


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for data in iter(lambda: source.read(READ_BYTES), b""):
            digest.update(data)
    return digest.hexdigest()


def head(url, opener=urllib.request.urlopen):
    request = urllib.request.Request(url, method="HEAD", headers={"Accept-Encoding": "identity"})
    with opener(request, timeout=60) as response:
        length = response.headers.get("Content-Length", "")
        etag = response.headers.get("ETag", "")
        if response.status != 200 or not re.fullmatch(r"[0-9]+", length) or int(length) <= 0:
            raise RangeError("HEAD must return status 200 and positive Content-Length")
        if not re.fullmatch(r'"[^"\r\n]+"', etag):
            raise RangeError("A strong ETag is required")
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise RangeError("Encoded archive responses are unsupported")
        return {"url": url, "archive_bytes": int(length), "etag": etag}


def read_range(identity, start, end, sink, *, opener=urllib.request.urlopen):
    """Stream an exact range to sink in bounded reads, checking source identity."""
    expected = end - start + 1
    if start < 0 or end < start or end >= identity["archive_bytes"]:
        raise ValueError("Invalid range bounds")
    request = urllib.request.Request(identity["url"], headers={
        "Range": f"bytes={start}-{end}", "If-Match": identity["etag"],
        "Accept-Encoding": "identity",
    })
    count = 0
    digest = hashlib.sha256()
    with opener(request, timeout=120) as response:
        if response.status != 206:
            raise RangeError(f"Range ignored (status {response.status})")
        if response.headers.get("ETag") != identity["etag"]:
            raise RangeError("Archive ETag changed or is missing")
        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{identity['archive_bytes']}":
            raise RangeError("Unexpected Content-Range")
        if response.headers.get("Content-Length") != str(expected):
            raise RangeError("Unexpected range Content-Length")
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise RangeError("Encoded range response is unsupported")
        while count < expected:
            data = response.read(min(READ_BYTES, expected - count))
            if not data:
                raise RangeError("Truncated range response")
            if len(data) > expected - count:
                raise RangeError("Range response exceeded requested size")
            sink.write(data)
            digest.update(data)
            count += len(data)
        if response.read(1):
            raise RangeError("Range response exceeded declared size")
    return {"bytes": count, "sha256": digest.hexdigest()}


def atomic_json(path, data):
    """Publish progress only after complete chunk data has been fsynced."""
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x") as output:
            output.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def chunk_path(parts, index):
    return parts / f"{index:06d}.chunk"


def chunk_bounds(index, chunk_bytes, size):
    start = index * chunk_bytes
    return start, min(start + chunk_bytes, size) - 1


def fetch_chunk(identity, parts, index, chunk_bytes, opener):
    target = chunk_path(parts, index)
    temporary = target.with_name(target.name + ".partial-" + uuid.uuid4().hex)
    start, end = chunk_bounds(index, chunk_bytes, identity["archive_bytes"])
    try:
        for attempt in range(3):
            try:
                with temporary.open("wb") as output:
                    record = read_range(identity, start, end, output, opener=opener)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, target)
                return record
            except RangeError:
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def load_manifest(parts, identity, chunk_bytes):
    path = parts / "progress.json"
    expected = {**identity, "chunk_bytes": chunk_bytes, "format_version": 1}
    if path.is_symlink():
        raise ValueError("Progress manifest must not be a symlink")
    if path.exists():
        manifest = json.loads(path.read_text())
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise RangeError("Resume manifest source, ETag, size, or chunk size changed")
        if not isinstance(manifest.get("completed"), dict):
            raise ValueError("Invalid completed-chunk manifest")
        count = (identity["archive_bytes"] + chunk_bytes - 1) // chunk_bytes
        for key, record in list(manifest["completed"].items()):
            if not key.isdigit() or str(int(key)) != key or int(key) >= count:
                raise ValueError("Invalid completed chunk index")
            start, end = chunk_bounds(int(key), chunk_bytes, identity["archive_bytes"])
            target = chunk_path(parts, int(key))
            if (not target.is_file() or target.is_symlink() or
                    target.stat().st_size != end - start + 1 or
                    record.get("bytes") != end - start + 1 or
                    fingerprint(target) != record.get("sha256")):
                raise ValueError(f"Completed chunk failed size/SHA256 verification: {key}")
    else:
        manifest = {**expected, "completed": {}, "created_at": datetime.now(timezone.utc).isoformat()}
        atomic_json(path, manifest)
    return manifest


def import_prefix(prefix, identity, parts, manifest, *, opener=urllib.request.urlopen):
    """Reuse complete chunks only after remote beginning/tail samples match."""
    import io
    prefix = Path(prefix).resolve()
    before = prefix.stat()
    length = before.st_size
    if not prefix.is_file() or length <= 0 or length > identity["archive_bytes"]:
        raise ValueError("Resume prefix must be a nonempty regular partial archive")
    sample_size = min(PREFIX_SAMPLE_BYTES, length)
    with prefix.open("rb") as source:
        for start in sorted({0, length - sample_size}):
            remote = io.BytesIO()
            read_range(identity, start, start + sample_size - 1, remote, opener=opener)
            source.seek(start)
            if source.read(sample_size) != remote.getvalue():
                raise RangeError("Existing prefix does not match the guarded remote archive")
        chunk_bytes = manifest["chunk_bytes"]
        complete = length // chunk_bytes
        if length == identity["archive_bytes"] and length % chunk_bytes:
            complete += 1
        for index in range(complete):
            if str(index) in manifest["completed"]:
                continue
            start, end = chunk_bounds(index, chunk_bytes, identity["archive_bytes"])
            source.seek(start)
            target = chunk_path(parts, index)
            temporary = target.with_name(target.name + ".import-" + uuid.uuid4().hex)
            digest, count = hashlib.sha256(), 0
            try:
                with temporary.open("xb") as output:
                    while count < end - start + 1:
                        data = source.read(min(READ_BYTES, end - start + 1 - count))
                        if not data:
                            raise ValueError("Prefix changed while importing")
                        output.write(data)
                        digest.update(data)
                        count += len(data)
                    output.flush()
                    os.fsync(output.fileno())
                after = prefix.stat()
                if (before.st_ino, before.st_dev, before.st_size, before.st_mtime_ns) != (
                        after.st_ino, after.st_dev, after.st_size, after.st_mtime_ns):
                    raise ValueError("Prefix changed while importing; stop the sequential downloader first")
                os.replace(temporary, target)
                manifest["completed"][str(index)] = {"bytes": count, "sha256": digest.hexdigest(), "origin": "validated-prefix"}
                atomic_json(parts / "progress.json", manifest)
            finally:
                temporary.unlink(missing_ok=True)
    manifest["prefix_import"] = {"path": str(prefix), "validated_bytes": length,
                                 "imported_complete_chunks": complete, "sample_bytes": sample_size}
    atomic_json(parts / "progress.json", manifest)


def download_chunks(identity, parts, manifest, workers, opener, progress=None):
    chunk_bytes = manifest["chunk_bytes"]
    count = (identity["archive_bytes"] + chunk_bytes - 1) // chunk_bytes
    pending = iter(index for index in range(count) if str(index) not in manifest["completed"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        def submit():
            index = next(pending, None)
            if index is not None:
                active[pool.submit(fetch_chunk, identity, parts, index, chunk_bytes, opener)] = index
        for _ in range(workers):
            submit()
        try:
            while active:
                done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    index = active.pop(future)
                    manifest["completed"][str(index)] = future.result()
                    atomic_json(parts / "progress.json", manifest)
                    if progress:
                        progress(manifest)
                    submit()
        except BaseException:
            for future in active:
                future.cancel()
            raise
    if len(manifest["completed"]) != count:
        raise ValueError("Not all chunks are complete")


def assemble(identity, parts, manifest, archive, expected_sha256=None):
    """Assemble solely from verified completed chunks, never sparse file length."""
    count = (identity["archive_bytes"] + manifest["chunk_bytes"] - 1) // manifest["chunk_bytes"]
    if set(manifest["completed"]) != {str(index) for index in range(count)}:
        raise ValueError("Cannot assemble incomplete chunk manifest")
    temporary = archive.with_name(archive.name + ".assembling-" + uuid.uuid4().hex)
    digest, total = hashlib.sha256(), 0
    try:
        with temporary.open("xb") as output:
            for index in range(count):
                chunk_digest, size = hashlib.sha256(), 0
                with chunk_path(parts, index).open("rb") as source:
                    for data in iter(lambda: source.read(READ_BYTES), b""):
                        output.write(data)
                        digest.update(data)
                        chunk_digest.update(data)
                        size += len(data)
                record = manifest["completed"][str(index)]
                if size != record["bytes"] or chunk_digest.hexdigest() != record["sha256"]:
                    raise ValueError(f"Chunk {index} changed during assembly")
                total += size
            if total != identity["archive_bytes"]:
                raise ValueError("Assembled archive size mismatch")
            checksum = digest.hexdigest()
            if expected_sha256 and checksum.lower() != expected_sha256.lower():
                raise ValueError("Publisher-supplied archive SHA256 mismatch")
            output.flush()
            os.fsync(output.fileno())
        # Atomic commit rejects any existing archive instead of overwriting it.
        os.link(temporary, archive)
        return checksum
    finally:
        temporary.unlink(missing_ok=True)


def extraction_plan(archive, destination):
    files, names, bytes_needed = [], set(), 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            name = member.filename
            path = PurePosixPath(name)
            if (not name or path.is_absolute() or "\\" in name or
                    any(part in ("", ".", "..") for part in name.rstrip("/").split("/")) or
                    ":" in path.parts[0] or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Unsafe ZIP entry: {name}")
            if stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Unsafe ZIP entry: {name}")
            if name in names:
                raise ValueError(f"Duplicate ZIP entry: {name}")
            names.add(name)
            target = destination.joinpath(*path.parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f"Unsafe extraction target: {name}")
            for parent in (target, *target.parents):
                if parent.is_symlink():
                    raise ValueError(f"Symlink in extraction path: {parent}")
            if member.is_dir():
                if target.exists() and not target.is_dir():
                    raise FileExistsError(f"Extraction directory collides with a file: {target}")
            else:
                if target.exists():
                    raise FileExistsError(f"Refusing to overwrite extracted file: {target}")
                files.append({"name": name, "bytes": member.file_size, "crc32": f"{member.CRC:08x}"})
                bytes_needed += member.file_size
    return files, bytes_needed


def extract_verified(archive, destination, minimum_free_bytes):
    files, bytes_needed = extraction_plan(archive, destination)
    if shutil.disk_usage(destination).free < bytes_needed + minimum_free_bytes:
        raise OSError(f"Need {bytes_needed + minimum_free_bytes} free bytes for extraction and reserve")
    committed = []
    with tempfile.TemporaryDirectory(prefix=".full-extract-", dir=destination) as temporary:
        stage = Path(temporary)
        # The shared helper checks traversal/symlinks and zipfile verifies CRC during extraction.
        safe_extract(archive, stage)
        try:
            for member in files:
                source = stage.joinpath(*PurePosixPath(member["name"]).parts)
                if source.stat().st_size != member["bytes"]:
                    raise ValueError(f"Extracted size mismatch: {member['name']}")
                target = destination.joinpath(*PurePosixPath(member["name"]).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                for parent in (target, *target.parents):
                    if parent.is_symlink():
                        raise ValueError(f"Symlink in extraction path: {parent}")
                os.link(source, target)
                committed.append(target)
        except BaseException:
            for target in reversed(committed):
                target.unlink()
            raise
    return files, bytes_needed


def acquire(destination, *, url=DATASET, workers=4, chunk_bytes=CHUNK_BYTES,
            minimum_free_bytes=2 * GIB, resume_prefix=None, expected_sha256=None,
            keep_parts=False, opener=urllib.request.urlopen, progress=None):
    if not 1 <= workers <= 8 or chunk_bytes <= 0 or minimum_free_bytes < 0:
        raise ValueError("Workers must be 1..8; chunk size positive; free reserve nonnegative")
    identity = head(url, opener)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "big-broiler_v1.zip"
    parts = destination / ".big-broiler_v1.parts"
    if parts.is_symlink():
        raise ValueError("Chunk directory must not be a symlink")
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing archive: {archive}")
    if (destination / "big-broiler").exists() or (destination / "big-broiler").is_symlink():
        raise FileExistsError("Destination already contains extracted dataset paths")
    parts.mkdir(exist_ok=True)
    manifest = load_manifest(parts, identity, chunk_bytes)
    completed_bytes = sum(record["bytes"] for record in manifest["completed"].values())
    if shutil.disk_usage(destination).free < 2 * identity["archive_bytes"] - completed_bytes + minimum_free_bytes:
        raise OSError("Allow room for remaining chunks, assembled archive, and the free reserve")
    if resume_prefix:
        manifest["stage"] = "importing_prefix"
        atomic_json(parts / "progress.json", manifest)
        if progress:
            progress(manifest)
        import_prefix(resume_prefix, identity, parts, manifest, opener=opener)
    manifest["stage"] = "downloading"
    atomic_json(parts / "progress.json", manifest)
    download_chunks(identity, parts, manifest, workers, opener, progress)
    manifest["stage"] = "assembling"
    atomic_json(parts / "progress.json", manifest)
    if progress:
        progress(manifest)
    checksum = assemble(identity, parts, manifest, archive, expected_sha256)
    manifest["archive_sha256"] = checksum
    manifest["assembled_archive"] = str(archive)
    atomic_json(parts / "progress.json", manifest)
    # Keep resumable chunks until the assembled archive has passed complete extraction/CRC checks.
    manifest["stage"] = "extracting"
    atomic_json(parts / "progress.json", manifest)
    if progress:
        progress(manifest)
    selected, total = extract_verified(archive, destination, minimum_free_bytes)
    record = {**identity, "destination": str(destination), "archive_sha256": checksum,
              "checksum_authenticity": "publisher-supplied hash checked" if expected_sha256 else "local content fingerprint; publisher hash unavailable",
              "crc_verification": "all extracted members verified by zipfile",
              "workers": workers, "chunk_bytes": chunk_bytes,
              "extracted_bytes": total, "extracted_members": selected,
              "completed_at": datetime.now(timezone.utc).isoformat(),
              "prefix_import": manifest.get("prefix_import")}
    metadata = destination.parent / f"{destination.name}.full-{uuid.uuid4().hex}.acquisition.json"
    with metadata.open("x") as output:
        output.write(json.dumps(record, indent=2) + "\n")
        output.flush()
        os.fsync(output.fileno())
    manifest["stage"] = "complete"
    manifest["extracted_bytes"] = total
    manifest["metadata_path"] = str(metadata)
    manifest["completed_at"] = record["completed_at"]
    atomic_json(parts / "progress.json", manifest)
    if progress:
        progress(manifest)
    if not keep_parts:
        for key in manifest["completed"]:
            chunk_path(parts, int(key)).unlink()
    record["progress_path"] = str(parts / "progress.json")
    record["metadata_path"] = str(metadata)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-bytes", type=int, default=CHUNK_BYTES)
    parser.add_argument("--minimum-free-bytes", type=int, default=2 * GIB)
    parser.add_argument("--resume-prefix", type=Path, help="Stopped sequential .part archive; compare remote 256 KiB beginning/tail before importing complete chunks")
    parser.add_argument("--sha256", help="Publisher-supplied archive SHA256, if available")
    parser.add_argument("--keep-parts", action="store_true", help="Keep downloaded chunks after successful extraction; progress.json is always retained")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8 or not 256 * 1024 <= args.chunk_bytes <= 64 * MIB or args.minimum_free_bytes < 0:
        parser.error("Use workers 1..8, chunk bytes 256 KiB..64 MiB, and a nonnegative reserve")
    plan = {"mode": "execute" if args.execute else "plan", "source": DATASET,
            "destination": str(args.destination), "workers": args.workers,
            "chunk_bytes": args.chunk_bytes, "resume_prefix": str(args.resume_prefix) if args.resume_prefix else None,
            "minimum_free_bytes": args.minimum_free_bytes}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    started, last_report, last_stage = time.monotonic(), [0.0], [None]
    def progress(manifest):
        now = time.monotonic()
        if now - last_report[0] >= 20 or manifest.get("stage") != last_stage[0]:
            completed = sum(value["bytes"] for value in manifest["completed"].values())
            print(json.dumps({"stage": manifest.get("stage"), "completed_bytes": completed, "archive_bytes": manifest["archive_bytes"],
                              "completed_chunks": len(manifest["completed"]),
                              "elapsed_seconds": round(now - started, 1)}), flush=True)
            last_report[0] = now
            last_stage[0] = manifest.get("stage")
    result = acquire(args.destination, workers=args.workers, chunk_bytes=args.chunk_bytes,
                     minimum_free_bytes=args.minimum_free_bytes, resume_prefix=args.resume_prefix,
                     expected_sha256=args.sha256, keep_parts=args.keep_parts, progress=progress)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
