"""Offline tests for resumable full-dataset range acquisition."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import tempfile
import threading
import time
import unittest
from unittest import mock
import zipfile

SPEC = importlib.util.spec_from_file_location(
    "download_dataset", Path(__file__).resolve().parents[1] / "scripts/download_dataset.py")
dataset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dataset)


def make_zip(extra=()):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("big-broiler/dataset_manifest.csv", b"video,split\none,train\n")
        archive.writestr("big-broiler/annotations/one.csv", b"frame,x,y\n1,2,3\n")
        archive.writestr("big-broiler/videos/one.mp4", b"video" * 1024)
        for name, data in extra:
            archive.writestr(name, data)
    return output.getvalue()


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def read(self, size=-1):
        if size < 0 or size > dataset.READ_BYTES:
            raise AssertionError("Unbounded HTTP read")
        return super().read(size)


class FakeHTTP:
    def __init__(self, data, fault=None, delay=0):
        self.data, self.fault, self.delay = data, fault, delay
        self.requests = []
        self.lock = threading.Lock()
        self.active = self.max_active = 0

    def __call__(self, request, timeout):
        with self.lock:
            self.requests.append(request)
        etag = '"source-version"'
        if request.get_method() == "HEAD":
            return Response(b"", 200, {"ETag": 'W/"source-version"' if self.fault == "weak" else etag,
                                       "Content-Length": str(len(self.data))})
        if request.get_header("If-match") != etag:
            raise AssertionError("Missing strong If-Match")
        if request.get_header("Accept-encoding") != "identity":
            raise AssertionError("Missing identity encoding")
        with self.lock:
            self.active += 1
            self.max_active = max(self.active, self.max_active)
        try:
            if self.delay:
                time.sleep(self.delay)
        finally:
            with self.lock:
                self.active -= 1
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        body = self.data[start:end + 1]
        headers = {"ETag": etag, "Content-Length": str(len(body)),
                   "Content-Range": f"bytes {start}-{end}/{len(self.data)}"}
        status = 206
        if self.fault == "ignored":
            status = 200
        elif self.fault == "changed":
            headers["ETag"] = '"changed"'
        elif self.fault == "range":
            headers["Content-Range"] = f"bytes {start}-{end}/{len(self.data)+1}"
        elif self.fault == "length":
            headers["Content-Length"] = str(len(body)+1)
        elif self.fault == "short":
            body = body[:-1]
        elif self.fault == "excess":
            body += b"x"
        return Response(body, status, headers)


class DatasetDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.destination = self.root / "raw"
        self.data = make_zip()
        self.http = FakeHTTP(self.data)
        self.identity = {"url": dataset.DATASET, "archive_bytes": len(self.data), "etag": '"source-version"'}

    def tearDown(self):
        self.temporary.cleanup()

    def acquire(self, **kwargs):
        return dataset.acquire(self.destination, chunk_bytes=512, minimum_free_bytes=0,
                               opener=self.http, **kwargs)

    def test_parallel_acquisition_crc_sha256_and_visible_progress(self):
        self.http.delay = 0.005
        stages = []
        result = self.acquire(progress=lambda manifest: stages.append(manifest["stage"]))
        self.assertGreater(self.http.max_active, 1)
        self.assertLessEqual(self.http.max_active, 4)
        archive = self.destination / "big-broiler_v1.zip"
        self.assertEqual(archive.read_bytes(), self.data)
        self.assertEqual(result["archive_sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertTrue((self.destination / "big-broiler/videos/one.mp4").exists())
        progress = json.loads(Path(result["progress_path"]).read_text())
        self.assertEqual(progress["stage"], "complete")
        self.assertEqual(progress["etag"], self.identity["etag"])
        self.assertEqual(progress["archive_bytes"], len(self.data))
        self.assertEqual(progress["metadata_path"], result["metadata_path"])
        self.assertIn("assembling", stages)
        self.assertIn("extracting", stages)
        self.assertEqual(list(Path(result["progress_path"]).parent.glob("*.chunk")), [])
        self.assertTrue(Path(result["metadata_path"]).exists())

    def test_resume_only_verified_manifest_chunks(self):
        parts = self.destination / ".big-broiler_v1.parts"
        parts.mkdir(parents=True)
        manifest = dataset.load_manifest(parts, self.identity, 512)
        for index in (0, 1):
            manifest["completed"][str(index)] = dataset.fetch_chunk(self.identity, parts, index, 512, self.http)
        dataset.atomic_json(parts / "progress.json", manifest)
        self.http.requests.clear()
        result = self.acquire(keep_parts=True)
        ranges = [request.get_header("Range") for request in self.http.requests[1:]]
        self.assertNotIn("bytes=0-511", ranges)
        self.assertNotIn("bytes=512-1023", ranges)
        self.assertEqual(Path(self.destination / "big-broiler_v1.zip").read_bytes(), self.data)
        self.assertTrue(list(Path(result["progress_path"]).parent.glob("*.chunk")))

    def test_corrupted_resume_chunk_and_changed_manifest_rejected(self):
        parts = self.destination / ".big-broiler_v1.parts"
        parts.mkdir(parents=True)
        manifest = dataset.load_manifest(parts, self.identity, 512)
        manifest["completed"]["0"] = dataset.fetch_chunk(self.identity, parts, 0, 512, self.http)
        dataset.atomic_json(parts / "progress.json", manifest)
        dataset.chunk_path(parts, 0).write_bytes(b"x" * 512)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.acquire()
        manifest["etag"] = '"changed"'
        dataset.atomic_json(parts / "progress.json", manifest)
        with self.assertRaisesRegex(dataset.RangeError, "changed"):
            self.acquire()

    def test_untracked_or_sparse_files_do_not_count_as_completed(self):
        parts = self.destination / ".big-broiler_v1.parts"
        parts.mkdir(parents=True)
        dataset.chunk_path(parts, 0).write_bytes(b"x" * 512)
        with (self.destination / "big-broiler_v1.zip.part").open("wb") as sparse:
            sparse.truncate(len(self.data))
        self.acquire()
        ranges = [request.get_header("Range") for request in self.http.requests[1:]]
        self.assertIn("bytes=0-511", ranges)
        self.assertEqual((self.destination / "big-broiler_v1.zip").read_bytes(), self.data)

    def test_guarded_prefix_import_skips_complete_chunks_and_preserves_source(self):
        self.destination.mkdir()
        prefix = self.destination / "big-broiler_v1.zip.part"
        original = self.data[:1024 + 111]
        prefix.write_bytes(original)
        result = self.acquire(resume_prefix=prefix)
        self.assertEqual(prefix.read_bytes(), original)
        self.assertEqual(result["prefix_import"]["imported_complete_chunks"], 2)
        ranges = [request.get_header("Range") for request in self.http.requests[1:]]
        self.assertNotIn("bytes=0-511", ranges)
        self.assertNotIn("bytes=512-1023", ranges)
        self.assertEqual((self.destination / "big-broiler_v1.zip").read_bytes(), self.data)

    def test_prefix_beginning_and_tail_samples_are_compared(self):
        data = bytes(range(256)) * 4096
        http = FakeHTTP(data)
        identity = {**self.identity, "archive_bytes": len(data)}
        parts = self.root / "parts"
        parts.mkdir()
        manifest = dataset.load_manifest(parts, identity, 128 * 1024)
        prefix = self.root / "prefix.part"
        prefix.write_bytes(data[:800 * 1024])
        dataset.import_prefix(prefix, identity, parts, manifest, opener=http)
        self.assertEqual([r.get_header("Range") for r in http.requests],
                         ["bytes=0-262143", "bytes=557056-819199"])
        self.assertEqual(len(manifest["completed"]), 6)
        prefix.write_bytes(b"x" + prefix.read_bytes()[1:])
        with self.assertRaisesRegex(dataset.RangeError, "does not match"):
            dataset.import_prefix(prefix, identity, parts, manifest, opener=http)

    def test_rejects_existing_archive_or_extracted_dataset_before_ranges(self):
        for collision in ("big-broiler_v1.zip", "big-broiler"):
            with self.subTest(collision=collision):
                self.destination.mkdir(exist_ok=True)
                target = self.destination / collision
                target.write_bytes(b"existing")
                with self.assertRaises(FileExistsError):
                    self.acquire()
                self.assertEqual(target.read_bytes(), b"existing")
                self.assertEqual(len(self.http.requests), 1)
                target.unlink()
                self.http.requests.clear()

    def test_http_failures_and_hash_mismatch_preserve_resume_data(self):
        for fault in ("weak", "ignored", "changed", "range", "length", "short", "excess"):
            with self.subTest(fault=fault):
                self.http.fault = fault
                with self.assertRaises(dataset.RangeError):
                    self.acquire()
                self.assertFalse((self.destination / "big-broiler_v1.zip").exists())
                if self.destination.exists():
                    self.assertEqual(list(self.destination.rglob("*.partial-*")), [])
        self.http.fault = None
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.acquire(expected_sha256="0" * 64)
        self.assertFalse((self.destination / "big-broiler_v1.zip").exists())
        manifest = json.loads((self.destination / ".big-broiler_v1.parts/progress.json").read_text())
        self.assertGreater(len(manifest["completed"]), 0)
        self.assertEqual(manifest["stage"], "assembling")

    def test_crc_failure_preserves_archive_and_chunks_without_extracted_data(self):
        data = bytearray(self.data)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo("big-broiler/annotations/one.csv")
            offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        data[offset] ^= 1
        self.http.data = bytes(data)
        with self.assertRaises(zipfile.BadZipFile):
            self.acquire()
        self.assertTrue((self.destination / "big-broiler_v1.zip").exists())
        self.assertFalse((self.destination / "big-broiler").exists())
        self.assertTrue(list(self.destination.rglob("*.chunk")))
        self.assertEqual(list(self.root.glob("*.acquisition.json")), [])

    def test_unsafe_paths_symlinks_duplicate_entries_and_overwrites_rejected(self):
        for name in ("../escape", "/escape", "big-broiler/../escape", "C:/escape", "big-broiler\\escape"):
            with self.subTest(name=name):
                archive = self.root / "unsafe.zip"
                archive.write_bytes(make_zip([(name, b"bad")]))
                with self.assertRaises(ValueError):
                    dataset.extract_verified(archive, self.root, 0)
                self.assertFalse((self.root / "big-broiler").exists())
        info = zipfile.ZipInfo("big-broiler/link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.write_bytes(make_zip([(info, b"target")]))
        with self.assertRaises(ValueError):
            dataset.extract_verified(archive, self.root, 0)
        archive.write_bytes(self.data)
        target = self.root / "big-broiler/annotations/one.csv"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            dataset.extract_verified(archive, self.root, 0)
        self.assertEqual(target.read_bytes(), b"keep")

    def test_disk_budget_prevents_download_ranges(self):
        with mock.patch.object(dataset.shutil, "disk_usage", return_value=mock.Mock(free=0)):
            with self.assertRaises(OSError):
                self.acquire()
        self.assertEqual(len(self.http.requests), 1)
        self.assertFalse((self.destination / "big-broiler_v1.zip").exists())

    def test_default_plan_is_offline(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), mock.patch.object(dataset, "head", side_effect=AssertionError("network in plan")):
            dataset.main(["--destination", str(self.destination)])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["mode"], "plan")
        self.assertEqual(plan["workers"], 4)
        self.assertEqual(plan["chunk_bytes"], 32 * dataset.MIB)
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
