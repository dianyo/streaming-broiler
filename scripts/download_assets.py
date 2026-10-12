#!/usr/bin/env python3
"""Remote-only acquisition helper. Prints a plan unless --execute is supplied."""

import argparse
import hashlib
import json
import platform
import shutil
import stat
import subprocess
import urllib.request
import zipfile
from pathlib import Path

REPOS = {
    "upstream": "https://github.com/decide-ugent/big-broiler-dataset.git",
    "bytetrack": "https://github.com/ifzhang/ByteTrack.git",
    "ocsort": "https://github.com/noahcao/OC_SORT.git",
    "trackeval": "https://github.com/JonathonLuiten/TrackEval.git",
    "onlinetas": "https://github.com/QingZhong1996/OnlineTAS.git",
}
DATASET = "https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe ZIP entry: {member.filename}")
        z.extractall(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["dataset", "encoder", *REPOS])
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument(
        "--revision", help="Pin a repository/model commit; resolved revision is recorded"
    )
    parser.add_argument("--model-id", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    parser.add_argument("--sha256", help="Expected dataset archive hash, if supplied by publisher")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = (
        DATASET
        if args.asset == "dataset"
        else args.model_id
        if args.asset == "encoder"
        else REPOS[args.asset]
    )
    plan = {
        "asset": args.asset,
        "source": source,
        "destination": str(args.destination),
        "revision": args.revision,
        "license": "See upstream license/model access conditions; dataset and preprocessing are AGPL-3.0",
    }
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return
    if platform.system() != "Linux":
        parser.error("Acquisition is restricted to the remote Linux VM; local download is disabled")
    destination = args.destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Destination is not empty: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.asset == "dataset":
        if shutil.disk_usage(destination.parent).free < 75 * 1024**3:
            raise OSError("Allow at least 75 GiB free space for the archive and extraction")
        destination.mkdir(exist_ok=True)
        archive = destination / "big-broiler_v1.zip"
        temporary = archive.with_suffix(".zip.part")
        with urllib.request.urlopen(DATASET, timeout=60) as response, temporary.open("wb") as f:
            shutil.copyfileobj(response, f, length=1024 * 1024)
        checksum = sha256(temporary)
        if args.sha256 and checksum != args.sha256:
            raise ValueError("Archive SHA256 mismatch")
        temporary.replace(archive)
        safe_extract(archive, destination)
        plan["archive_sha256"] = checksum
        plan["checksum_authenticity"] = (
            "publisher-supplied hash checked"
            if args.sha256
            else "local content fingerprint only; publisher hash unavailable"
        )
    elif args.asset == "encoder":
        from huggingface_hub import HfApi, snapshot_download

        revision = HfApi().model_info(args.model_id, revision=args.revision or "main").sha
        snapshot_download(args.model_id, revision=revision, local_dir=str(destination))
        plan["resolved_revision"] = revision
    else:
        subprocess.run(["git", "clone", REPOS[args.asset], str(destination)], check=True)
        if args.revision:
            subprocess.run(
                ["git", "-C", str(destination), "checkout", "--detach", args.revision], check=True
            )
        plan["resolved_revision"] = subprocess.check_output(
            ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True
        ).strip()
    # Keep acquisition metadata beside weights: never change a weight-directory fingerprint.
    record = destination.parent / (destination.name + ".acquisition.json")
    record.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
