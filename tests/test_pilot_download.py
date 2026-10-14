"""Offline tests for guarded, bounded pilot acquisition."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock
import zipfile

SPEC = importlib.util.spec_from_file_location(
    "download_pilot", Path(__file__).resolve().parents[1] / "scripts/download_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


def make_archive(extra=(), compression=zipfile.ZIP_STORED):
    content = {
        "big-broiler/annotations/one.csv": b"frame,x,y\n1,2,3\n",
        "big-broiler/annotations/two.csv": b"frame,x,y\n2,3,4\n",
        "big-broiler/dataset_manifest.csv": b"video,split\none,train\n",
        "big-broiler/videos/one.mp4": b"video one" * 100,
        "big-broiler/videos/two.mp4": b"video two" * 100,
        "big-broiler/README.txt": b"unselected",
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression) as archive:
        for name, data in content.items():
            archive.writestr(name, data)
        for name, data in extra:
            archive.writestr(name, data)
    return output.getvalue(), content


class Response(io.BytesIO):
    def __init__(self, body, status, headers, owner):
        super().__init__(body)
        self.status, self.headers, self.owner = status, headers, owner

    def read(self, size=-1):
        self.owner.read_sizes.append(size)
        if size < 0:
            raise AssertionError("Unbounded HTTP read")
        return super().read(size)


class FakeHTTP:
    def __init__(self, data, fault=None):
        self.data, self.fault = data, fault
        self.requests, self.read_sizes = [], []

    def __call__(self, request, timeout):
        self.requests.append(request)
        etag = '"test-version"'
        if request.get_method() == "HEAD":
            if self.fault == "weak":
                etag = 'W/"test-version"'
            return Response(b"", 200, {"Content-Length": str(len(self.data)), "ETag": etag}, self)
        self.assert_if_match(request)
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        body = self.data[start:end + 1]
        headers = {"Content-Length": str(len(body)), "Content-Range": f"bytes {start}-{end}/{len(self.data)}", "ETag": etag}
        status = 206
        if self.fault == "ignored":
            status = 200
        elif self.fault == "changed":
            headers["ETag"] = '"changed-version"'
        elif self.fault == "missing_etag":
            del headers["ETag"]
        elif self.fault == "wrong_range":
            headers["Content-Range"] = f"bytes {start}-{end}/{len(self.data) + 1}"
        elif self.fault == "wrong_length":
            headers["Content-Length"] = str(len(body) + 1)
        elif self.fault == "truncated":
            body = body[:-1]
        elif self.fault == "excess":
            body += b"x"
        return Response(body, status, headers, self)

    @staticmethod
    def assert_if_match(request):
        if request.get_header("If-match") != '"test-version"':
            raise AssertionError("Missing strong If-Match guard")
        if request.get_header("Accept-encoding") != "identity":
            raise AssertionError("Missing identity encoding")


class RangeReaderTests(unittest.TestCase):
    def test_seek_bounded_reads_and_lru_cache(self):
        data = bytes(range(256)) * 100
        http = FakeHTTP(data)
        with pilot.HTTPRangeReader("https://example/archive.zip", opener=http, block_size=1024, max_read=4096) as reader:
            self.assertEqual(reader.read(20), data[:20])
            reader.seek(10)
            self.assertEqual(reader.read(20), data[10:30])
            self.assertEqual(reader.requests, 1)
            reader.seek(-2000, io.SEEK_END)
            self.assertEqual(reader.read(2000), data[-2000:])
            self.assertLessEqual(len(reader.cache), 2)
            self.assertEqual(reader.read(), b"")
            reader.seek(0)
            with self.assertRaises(pilot.RangeError):
                reader.read()
            with self.assertRaises(ValueError):
                reader.seek(-1)
        self.assertTrue(all(0 <= n <= 65536 for n in http.read_sizes))
        self.assertTrue(all(request.get_header("Range") != f"bytes=0-{len(data)-1}"
                            for request in http.requests[1:]))

    def test_zip_small_reads_use_blocks_and_skip_unselected_payload(self):
        output = io.BytesIO()
        payload = b"v" * (3 * pilot.BLOCK_SIZE)
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("big-broiler/videos/one.mp4", payload)
            archive.writestr("unselected-padding.bin", b"p" * (5 * pilot.BLOCK_SIZE))
        http = FakeHTTP(output.getvalue())
        with pilot.HTTPRangeReader("https://example/archive.zip", opener=http) as reader:
            with zipfile.ZipFile(reader) as archive, archive.open("big-broiler/videos/one.mp4") as video:
                actual = b"".join(iter(lambda: video.read(4096), b""))
            self.assertEqual(actual, payload)
            self.assertLessEqual(reader.requests, 6)
            self.assertLess(reader.transferred, len(output.getvalue()))

    def test_total_network_budget_is_enforced_before_request(self):
        http = FakeHTTP(b"a" * 4096)
        with pilot.HTTPRangeReader("https://example/archive.zip", opener=http, block_size=1024) as reader:
            reader.transfer_limit = 1024
            reader.read(1)
            reader.seek(2048)
            with self.assertRaisesRegex(pilot.RangeError, "byte budget"):
                reader.read(1)
            self.assertEqual(reader.requests, 1)

    def test_rejects_unverified_http(self):
        for fault in ("weak", "ignored", "changed", "missing_etag", "wrong_range",
                      "wrong_length", "truncated", "excess"):
            with self.subTest(fault=fault), self.assertRaises(pilot.RangeError):
                with pilot.HTTPRangeReader("https://example/archive.zip", opener=FakeHTTP(b"a" * 2048, fault), block_size=1024) as reader:
                    reader.read(10)


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.destination = self.root / "raw"
        self.data, self.content = make_archive()
        self.http = FakeHTTP(self.data)

    def tearDown(self):
        self.temporary.cleanup()

    def acquire(self, **kwargs):
        return pilot.acquire(self.destination, opener=self.http, reserve_bytes=0, **kwargs)

    def test_all_annotations_manifest_and_exact_video_with_metadata(self):
        result = self.acquire(annotations=True, videos=["one"])
        expected = {name for name in self.content if name.endswith(".csv") or name.endswith("/one.mp4")}
        self.assertEqual({entry["name"] for entry in result["selected"]}, expected)
        for entry in result["selected"]:
            content = self.content[entry["name"]]
            self.assertEqual((self.destination / entry["name"]).read_bytes(), content)
            self.assertEqual(entry["actual_bytes"], len(content))
            self.assertEqual(entry["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(len(entry["crc32"]), 8)
        self.assertEqual(result["etag"], '"test-version"')
        self.assertGreater(result["http_bytes_downloaded"], 0)
        self.assertEqual(result["actual_uncompressed_bytes"], sum(len(self.content[name]) for name in expected))
        stored = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(stored["selected"], result["selected"])
        self.assertFalse((self.destination / "big-broiler/videos/two.mp4").exists())
        self.assertEqual(list(self.destination.glob(".pilot-*")), [])

    def test_additions_preserve_old_metadata_and_reject_overwrite(self):
        first = self.acquire(annotations=True)
        second = self.acquire(videos=["one"])
        self.assertNotEqual(first["metadata_path"], second["metadata_path"])
        self.assertTrue(Path(first["metadata_path"]).exists())
        with self.assertRaises(FileExistsError):
            self.acquire(videos=["one"])
        self.assertEqual(len(list(self.root.glob("*.acquisition.json"))), 2)

    def test_budget_and_disk_reserve_fail_before_writing(self):
        with self.assertRaisesRegex(ValueError, "exceed budget"):
            self.acquire(annotations=True, max_bytes=1)
        self.assertFalse(self.destination.exists())
        with mock.patch.object(pilot.shutil, "disk_usage", return_value=mock.Mock(free=0)):
            with self.assertRaises(OSError):
                self.acquire(annotations=True)
        self.assertFalse(self.destination.exists())

    def test_crc_failure_does_not_commit_any_file(self):
        corrupted = bytearray(self.data)
        with zipfile.ZipFile(io.BytesIO(self.data)) as archive:
            info = archive.getinfo("big-broiler/dataset_manifest.csv")
            offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        corrupted[offset] ^= 1
        self.http = FakeHTTP(bytes(corrupted))
        with self.assertRaises(zipfile.BadZipFile):
            self.acquire(annotations=True)
        self.assertFalse((self.destination / "big-broiler").exists())
        self.assertEqual(list(self.root.glob("*.acquisition.json")), [])

    def test_unsafe_archive_paths_and_symlinks_rejected(self):
        for name in ("../escape.csv", "/absolute.csv", "big-broiler/../escape.csv", "C:/escape.csv", "big-broiler\\escape.csv"):
            with self.subTest(name=name):
                data, _ = make_archive([(name, b"unsafe")])
                self.http = FakeHTTP(data)
                with self.assertRaisesRegex(ValueError, "Unsafe ZIP entry"):
                    self.acquire(annotations=True)
                self.assertFalse(self.destination.exists())
        info = zipfile.ZipInfo("big-broiler/link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        data, _ = make_archive([(info, b"target")])
        self.http = FakeHTTP(data)
        with self.assertRaisesRegex(ValueError, "Unsafe ZIP entry"):
            self.acquire(annotations=True)

    def test_symlink_inside_destination_rejected_but_root_alias_supported(self):
        self.destination.mkdir()
        other = self.root / "other"
        other.mkdir()
        (self.destination / "big-broiler").symlink_to(other, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            self.acquire(annotations=True)
        (self.destination / "big-broiler").unlink()
        alias = self.root / "alias"
        alias.symlink_to(self.destination, target_is_directory=True)
        result = pilot.acquire(alias, annotations=True, opener=self.http, reserve_bytes=0)
        self.assertEqual(result["destination"], str(self.destination))

    def test_missing_or_path_video_stems_rejected(self):
        for stem in ("missing", "one.mp4", "../one", "videos/one", ""):
            with self.subTest(stem=stem), self.assertRaises(ValueError):
                self.acquire(videos=[stem])
        self.assertFalse(self.destination.exists())

    def test_compressed_zip_supported(self):
        self.data, self.content = make_archive(compression=zipfile.ZIP_DEFLATED)
        self.http = FakeHTTP(self.data)
        result = self.acquire(annotations=True)
        self.assertEqual(len(result["selected"]), 3)

    def test_default_plan_is_offline_and_writes_nothing(self):
        with zipfile.ZipFile(io.BytesIO(self.data)) as archive:
            index = {"url": pilot.DATASET, "entries": [pilot.entry_record(info) for info in archive.infolist()]}
        index_path = self.root / "index.json"
        index_path.write_text(json.dumps(index))
        output = io.StringIO()
        with mock.patch.object(pilot, "acquire", side_effect=AssertionError("Plan executed acquisition")), contextlib.redirect_stdout(output):
            pilot.main(["--annotations", "--destination", str(self.destination), "--index", str(index_path), "--minimum-free-bytes", "0"])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["mode"], "plan")
        self.assertEqual(plan["network_requests"], 0)
        self.assertEqual(len(plan["selected"]), 3)
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
