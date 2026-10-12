from __future__ import annotations

from pathlib import Path

import numpy as np

from poultry.common import digest, read_json, write_json, fingerprint


def load_manifest(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported sequence manifest format")
    ids = [r["sequence_id"] for r in manifest["sequences"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sequence ids")
    return manifest


def load_sequence(root, row, features=False):
    with np.load(Path(root) / row["sequence_file"], allow_pickle=False) as file:
        arrays = {name: file[name] for name in file.files}
    if features:
        arrays["features"] = np.load(
            Path(root) / row["feature_file"], mmap_mode="r", allow_pickle=False
        )
    n = len(arrays["labels"])
    for name in ("frame_indices", "timestamps", "posture_labels", "crop_valid"):
        if len(arrays[name]) != n:
            raise ValueError(f"Misaligned {name} in {row['sequence_id']}")
    if n == 0 or np.any(np.diff(arrays["timestamps"]) <= 0):
        raise ValueError(f"Empty or unordered sequence: {row['sequence_id']}")
    if features and (len(arrays["features"]) != n or not np.isfinite(arrays["features"]).all()):
        raise ValueError(f"Invalid feature cache: {row['sequence_id']}")
    return arrays


def verify_feature_contract(root, manifest):
    """One encoder/sampling/label definition must be shared across a comparison."""
    contract = manifest.get("feature_contract")
    if not contract:
        raise ValueError("Feature cache has no feature_contract; run extract first")
    if contract["label_schema_sha256"] != digest(Path(root) / "label_schema.json"):
        raise ValueError("Feature cache taxonomy fingerprint does not match label schema")
    if contract.get("preparation_hash") != preparation_hash(manifest):
        raise ValueError("Feature cache preparation/filtering fingerprint does not match manifest")
    if contract.get("feature_content_hash") != feature_content_hash(manifest):
        raise ValueError("Feature content manifest fingerprint does not match declared cache")
    return fingerprint(contract)


def preparation_hash(manifest):
    return fingerprint(
        {
            "dataset_version": manifest["dataset_version"],
            "data_config": manifest["data_config"],
            "split_definition": manifest["split_definition"],
            "sequences": {
                row["sequence_id"]: {
                    key: row[key]
                    for key in (
                        "sequence_sha256",
                        "split",
                        "num_frames",
                        "native_start_frame",
                        "native_end_frame",
                    )
                }
                for row in manifest["sequences"]
            },
        }
    )


def feature_content_hash(manifest):
    return fingerprint({row["sequence_id"]: row["feature_sha256"] for row in manifest["sequences"]})


def save_manifest(root, manifest):
    write_json(Path(root) / "manifest.json", manifest)
