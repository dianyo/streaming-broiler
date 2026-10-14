#!/usr/bin/env python3
"""Acquire selected dataset members using guarded HTTP ranges; plan by default."""

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import urllib.request
import uuid
import zipfile

DATASET = "https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip"
GIB = 1024 ** 3
BLOCK_SIZE = 1024 ** 2
DEFAULT_INDEX = Path(__file__).resolve().parents[1] / "artifacts/checkpoints/archive_index.json"


class RangeError(OSError):
    """Remote object or range response could not be verified."""


class HTTPRangeReader(io.RawIOBase):
    """Seekable ZIP input with bounded HTTP reads and a two-block LRU cache."""

    def __init__(self, url, *, opener=urllib.request.urlopen, block_size=BLOCK_SIZE,
                 max_read=8 * BLOCK_SIZE, timeout=60):
        super().__init__()
        if block_size <= 0 or max_read <= 0:
            raise ValueError("Read bounds must be positive")
        self.url, self.opener, self.timeout = url, opener, timeout
        self.block_size, self.max_read = block_size, max_read
        self.pos = self.transferred = self.requests = 0
        # Bound metadata discovery before the archive has supplied a selection.
        self.transfer_limit = 16 * BLOCK_SIZE
        self.cache = OrderedDict()
        request = urllib.request.Request(url, method="HEAD", headers={"Accept-Encoding": "identity"})
        with opener(request, timeout=timeout) as response:
            if response.status != 200:
                raise RangeError(f"Unexpected HEAD status: {response.status}")
            self.length = self._length(response.headers.get("Content-Length"))
            self.etag = response.headers.get("ETag", "")
            if not re.fullmatch(r'"[^"\r\n]+"', self.etag):
                raise RangeError("A strong ETag is required for partial acquisition")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise RangeError("Encoded HTTP responses are unsupported")
        if self.length <= 0:
            raise RangeError("Archive must have a positive Content-Length")

    @staticmethod
    def _length(value):
        if value is None or not re.fullmatch(r"[0-9]+", value):
            raise RangeError("Missing or invalid Content-Length")
        return int(value)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self._checkClosed()
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.pos + offset
        elif whence == io.SEEK_END:
            position = self.length + offset
        else:
            raise ValueError("Invalid seek mode")
        if position < 0:
            raise ValueError("Negative seek")
        self.pos = position
        return position

    def _block(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.length) - 1
        expected = end - start + 1
        if self.transferred + expected > self.transfer_limit:
            raise RangeError("HTTP byte budget exceeded")
        request = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{end}", "If-Match": self.etag,
            "Accept-Encoding": "identity",
        })
        with self.opener(request, timeout=self.timeout) as response:
            self.requests += 1
            if response.status != 206:
                raise RangeError(f"Server ignored range request (status {response.status})")
            if response.headers.get("ETag") != self.etag:
                raise RangeError("Archive ETag changed or is missing")
            if response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.length}":
                raise RangeError("Unexpected Content-Range")
            if self._length(response.headers.get("Content-Length")) != expected:
                raise RangeError("Unexpected range Content-Length")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise RangeError("Encoded range response is unsupported")
            data = bytearray()
            while len(data) < expected:
                chunk = response.read(min(64 * 1024, expected - len(data)))
                self.transferred += len(chunk)
                if not chunk:
                    raise RangeError("Truncated range response")
                data.extend(chunk)
            extra = response.read(1)
            self.transferred += len(extra)
            if extra:
                raise RangeError("Range response exceeded declared length")
        data = bytes(data)
        self.cache[index] = data
        if len(self.cache) > 2:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        self._checkClosed()
        available = max(0, self.length - self.pos)
        size = available if size is None or size < 0 else min(size, available)
        if size > self.max_read:
            raise RangeError(f"ZIP read exceeds bounded read limit ({self.max_read} bytes)")
        pieces = []
        remaining = size
        while remaining:
            index, offset = divmod(self.pos, self.block_size)
            block = self._block(index)
            take = min(remaining, len(block) - offset)
            pieces.append(block[offset:offset + take])
            self.pos += take
            remaining -= take
        return b"".join(pieces)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.cache.clear()
        super().close()


def safe_member(name, external_attr=0):
    """Validate POSIX archive paths before selecting or writing any member."""
    path = PurePosixPath(name)
    if (not name or "\\" in name or path.is_absolute() or
            any(part in ("", ".", "..") for part in name.rstrip("/").split("/")) or
            ":" in path.parts[0] or stat.S_ISLNK(external_attr >> 16)):
        raise ValueError(f"Unsafe ZIP entry: {name}")
    mode = external_attr >> 16
    if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ValueError(f"Unsupported ZIP entry type: {name}")
    return path


def select_members(entries, annotations=False, videos=()):
    """Select all annotation CSVs + manifest, or exact requested video stems."""
    requested = set(videos)
    if any(not stem or PurePosixPath(stem).name != stem or "\\" in stem or
           stem in (".", "..") for stem in requested):
        raise ValueError("Video selections must be bare stems, without paths or extensions")
    selected, found, names = [], set(), set()
    manifest = "big-broiler/dataset_manifest.csv"
    for entry in entries:
        name = entry["name"]
        path = safe_member(name, entry.get("external_attr", 0))
        if name in names:
            raise ValueError(f"Duplicate ZIP entry: {name}")
        names.add(name)
        annotation = name.startswith("big-broiler/annotations/") and name.endswith(".csv")
        video = name.startswith("big-broiler/videos/") and path.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
        if (annotations and (annotation or name == manifest)) or (video and path.stem in requested):
            selected.append(entry)
            if video:
                if path.stem in found:
                    raise ValueError(f"Ambiguous video stem: {path.stem}")
                found.add(path.stem)
    if requested - found:
        raise ValueError(f"Video stems not found: {', '.join(sorted(requested - found))}")
    if annotations and (manifest not in {entry["name"] for entry in selected} or
                        not any(entry["name"].startswith("big-broiler/annotations/") for entry in selected)):
        raise ValueError("Archive is missing annotation CSVs or dataset_manifest.csv")
    if not selected:
        raise ValueError("No members selected; use --annotations and/or --videos STEM ...")
    return selected


def entry_record(info):
    return {"name": info.filename, "bytes": info.file_size, "compressed": info.compress_size,
            "crc32": f"{info.CRC:08x}", "external_attr": info.external_attr}


def preflight(destination, selected, max_bytes, reserve_bytes):
    if max_bytes < 0 or reserve_bytes < 0:
        raise ValueError("Size budget and free reserve must be nonnegative")
    total = sum(entry["bytes"] for entry in selected)
    if any(entry["bytes"] < 0 or entry["compressed"] < 0 for entry in selected):
        raise ValueError("Negative ZIP member size")
    if sum(entry["compressed"] for entry in selected) > max_bytes + len(selected) * 65536:
        raise ValueError("Selected compressed bytes exceed bounded acquisition budget")
    if total > max_bytes:
        raise ValueError(f"Selected uncompressed bytes {total} exceed budget {max_bytes}")
    destination = Path(destination).resolve()
    # Resolve the caller's destination alias, then inspect extraction paths.
    for entry in selected:
        target = destination.joinpath(*safe_member(entry["name"]).parts)
        for parent in (target, *target.parents):
            if parent.is_symlink():
                raise ValueError(f"Symlink in destination path: {parent}")
            if parent != target and parent.exists() and not parent.is_dir():
                raise ValueError(f"Non-directory in destination path: {parent}")
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite selected file: {target}")
    existing = destination
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < total + reserve_bytes:
        raise OSError(f"Need {total + reserve_bytes} free bytes including reserve")
    return destination, total


def acquire(destination, *, annotations=False, videos=(), max_bytes=2 * GIB,
            reserve_bytes=2 * GIB, url=DATASET, opener=urllib.request.urlopen):
    """Verify the remote archive and stage all selected members before committing."""
    with HTTPRangeReader(url, opener=opener) as remote, zipfile.ZipFile(remote) as archive:
        entries = [entry_record(info) for info in archive.infolist()]
        selected = select_members(entries, annotations, videos)
        destination, total = preflight(destination, selected, max_bytes, reserve_bytes)
        remote.transfer_limit = (remote.transferred + sum(entry["compressed"] for entry in selected)
                                 + (2 * len(selected) + 2) * BLOCK_SIZE)
        destination.mkdir(parents=True, exist_ok=True)
        records, committed = [], []
        with tempfile.TemporaryDirectory(prefix=".pilot-", dir=destination) as temporary:
            stage = Path(temporary)
            try:
                for index, entry in enumerate(selected):
                    checksum = hashlib.sha256()
                    count = 0
                    with archive.open(entry["name"]) as source, (stage / str(index)).open("xb") as output:
                        while True:
                            chunk = source.read(BLOCK_SIZE)
                            if not chunk:
                                break
                            count += len(chunk)
                            if count > entry["bytes"]:
                                raise ValueError(f"ZIP member exceeded declared size: {entry['name']}")
                            output.write(chunk)
                            checksum.update(chunk)
                    if count != entry["bytes"]:
                        raise ValueError(f"ZIP member size mismatch: {entry['name']}")
                    records.append({**entry, "actual_bytes": count, "sha256": checksum.hexdigest()})
                # Hard links atomically reject overwrite, even if a file appeared after preflight.
                for index, entry in enumerate(selected):
                    target = destination.joinpath(*PurePosixPath(entry["name"]).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Check again after staging to catch changed parent paths.
                    for parent in (target, *target.parents):
                        if parent.is_symlink():
                            raise ValueError(f"Symlink in destination path: {parent}")
                    os.link(stage / str(index), target)
                    committed.append(target)
                record = {
                    "source": url, "destination": str(destination),
                    "acquired_at": datetime.now(timezone.utc).isoformat(),
                    "archive_bytes": remote.length, "etag": remote.etag,
                    "http_bytes_downloaded": remote.transferred, "range_requests": remote.requests,
                    "selected_uncompressed_bytes": total,
                    "actual_uncompressed_bytes": sum(entry["actual_bytes"] for entry in records),
                    "max_uncompressed_bytes": max_bytes, "minimum_free_bytes": reserve_bytes,
                    "annotations": annotations, "video_stems": sorted(set(videos)),
                    "checksum_authenticity": "CRC verified; SHA256 is a local fingerprint, not a publisher hash",
                    "selected": records,
                }
                metadata = destination.parent / f"{destination.name}.pilot-{uuid.uuid4().hex}.acquisition.json"
                with metadata.open("x") as output:
                    output.write(json.dumps(record, indent=2) + "\n")
                record["metadata_path"] = str(metadata)
                return record
            except BaseException:
                for target in reversed(committed):
                    target.unlink()
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data/raw"))
    parser.add_argument("--annotations", action="store_true", help="All annotation CSVs and dataset_manifest.csv")
    parser.add_argument("--videos", nargs="+", default=[], metavar="STEM", help="Exact video stems to acquire")
    parser.add_argument("--max-uncompressed-bytes", type=int, default=2 * GIB)
    parser.add_argument("--minimum-free-bytes", type=int, default=2 * GIB)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="Cached ZIP index for offline planning")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.max_uncompressed_bytes < 0 or args.minimum_free_bytes < 0:
        parser.error("Size budget and free reserve must be nonnegative")
    if not args.annotations and not args.videos:
        parser.error("Select --annotations and/or --videos STEM ...")
    if args.execute:
        result = acquire(args.destination, annotations=args.annotations, videos=args.videos,
                         max_bytes=args.max_uncompressed_bytes, reserve_bytes=args.minimum_free_bytes)
    else:
        result = {"mode": "plan", "source": DATASET, "destination": str(args.destination),
                  "annotations": args.annotations, "video_stems": args.videos,
                  "max_uncompressed_bytes": args.max_uncompressed_bytes,
                  "minimum_free_bytes": args.minimum_free_bytes, "network_requests": 0}
        if args.index.exists():
            index = json.loads(args.index.read_text())
            if index.get("url") != DATASET:
                raise ValueError("Cached ZIP index belongs to another source")
            selected = select_members(index["entries"], args.annotations, args.videos)
            _, total = preflight(args.destination, selected, args.max_uncompressed_bytes, args.minimum_free_bytes)
            result.update(selected=selected, selected_uncompressed_bytes=total,
                          selected_compressed_bytes=sum(entry["compressed"] for entry in selected),
                          cached_etag=index.get("etag"), archive_bytes=index.get("archive_bytes"),
                          note="Offline index estimate; execution revalidates the live archive")
        else:
            result["note"] = "No cached index; execution will resolve selection and enforce budgets before writing"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
