import importlib.util
import json
import stat
import sys
import zipfile
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/archive_paper_bundle.py"
SPEC = importlib.util.spec_from_file_location("archive_paper_bundle", SCRIPT)
archive_paper_bundle = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = archive_paper_bundle
SPEC.loader.exec_module(archive_paper_bundle)


def test_bundle_includes_runs_artifacts_and_preserves_nested_symlinks(tmp_path):
    project = tmp_path / "project"
    for directory in ("configs", "docs", "environments", "scripts", "src", "tests", "artifacts"):
        (project / directory).mkdir(parents=True)
    mounted_runs = tmp_path / "mounted-runs"
    mounted_runs.mkdir()
    (project / "runs").symlink_to(mounted_runs, target_is_directory=True)
    (mounted_runs / "model").mkdir()
    (mounted_runs / "model/best.pt").write_bytes(b"checkpoint")
    external = tmp_path / "features"
    external.mkdir()
    (external / "large.npy").write_bytes(b"do not dereference")
    (mounted_runs / "model/features").symlink_to(external, target_is_directory=True)
    (project / "artifacts/result.json").write_text('{"score": 1}\n')
    (project / "configs/model.json").write_text("{}\n")
    (project / "README.md").write_text("test project\n")

    output = tmp_path / "paper.zip"
    archive_paper_bundle.create_bundle(project, output)
    verified = archive_paper_bundle.verify_bundle(output)
    assert verified["verified"]

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert "streaming-broiler/runs/model/best.pt" in names
        assert "streaming-broiler/artifacts/result.json" in names
        assert "streaming-broiler/runs/model/features" in names
        assert "streaming-broiler/runs/model/features/large.npy" not in names
        link = archive.getinfo("streaming-broiler/runs/model/features")
        assert stat.S_ISLNK(link.external_attr >> 16)
        manifest = json.loads(archive.read(archive_paper_bundle.MANIFEST_NAME))
        assert any(row["path"] == "runs/overnight_capacity/posttrain_test_batch/batch_plan.json"
                   and not row["present_at_archive_time"]
                   for row in manifest["expected_outputs"])


def test_dry_run_does_not_create_archive(tmp_path):
    project = tmp_path / "project"
    (project / "runs").mkdir(parents=True)
    (project / "artifacts").mkdir()
    output = tmp_path / "paper.zip"
    result = archive_paper_bundle.create_bundle(project, output, dry_run=True)
    assert not output.exists()
    assert result["entries"] == 0
