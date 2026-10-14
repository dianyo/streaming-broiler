"""Zero-copy temporal-stride views over an extracted feature cache."""
from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path

from poultry.common import digest, fingerprint, read_json, write_json
from poultry.data.store import (
    feature_content_hash,
    load_manifest,
    load_sequence,
    preparation_hash,
    save_manifest,
    verify_feature_contract,
)


def materialize_temporal_view(source, output, stride):
    source, output = Path(source).resolve(), Path(output).resolve()
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 2:
        raise ValueError("Temporal view stride must be an integer of at least two")
    source_manifest = load_manifest(source)
    source_contract_hash = verify_feature_contract(source, source_manifest)
    identity = {
        "source": str(source),
        "source_manifest_sha256": digest(source / "manifest.json"),
        "source_feature_contract_hash": source_contract_hash,
        "stride": stride,
        "phase_offsets": list(range(stride)),
    }
    receipt_path = output / "temporal_view.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        manifest = load_manifest(output)
        if receipt.get("identity") != identity or receipt.get("manifest_sha256") != digest(
            output / "manifest.json"
        ):
            raise ValueError(f"Existing temporal view has a different identity: {output}")
        verify_feature_contract(output, manifest)
        return output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Temporal view output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("label_schema.json", "filtering_report.json"):
        source_path = source / name
        if source_path.is_file():
            shutil.copy2(source_path, output / name)
    for name in ("features", "sequences"):
        source_path = source / name
        if not source_path.is_dir():
            raise FileNotFoundError(source_path)
        os.symlink(source_path, output / name, target_is_directory=True)

    manifest = copy.deepcopy(source_manifest)
    rows = []
    for source_row in source_manifest["sequences"]:
        arrays = load_sequence(source, source_row)
        for offset in range(min(stride, len(arrays["labels"]))):
            frame_indices = arrays["frame_indices"][offset::stride]
            row = dict(source_row)
            row.update(
                sequence_id=f"{source_row['sequence_id']}__stride{stride}_offset{offset}",
                num_frames=len(frame_indices),
                native_start_frame=int(frame_indices[0]),
                native_end_frame=int(frame_indices[-1]),
                temporal_stride=stride,
                temporal_offset=offset,
                temporal_source_sequence_id=source_row["sequence_id"],
            )
            rows.append(row)
    sample_fps = source_manifest["sample_fps"] / stride
    manifest["sequences"] = rows
    manifest["sample_fps"] = sample_fps
    manifest["data_config"]["sample_fps"] = sample_fps
    manifest["split_definition"] = {
        **source_manifest["split_definition"],
        "temporal_view": identity,
    }
    manifest["source_fingerprint"] = fingerprint(
        {"source": source_manifest["source_fingerprint"], "temporal_view": identity}
    )
    manifest["feature_contract"] = {
        **source_manifest["feature_contract"],
        "sample_fps": sample_fps,
        "source_fingerprint": manifest["source_fingerprint"],
        "label_schema_sha256": digest(output / "label_schema.json"),
        "temporal_view": identity,
    }
    manifest["feature_contract"]["preparation_hash"] = preparation_hash(manifest)
    manifest["feature_contract"]["feature_content_hash"] = feature_content_hash(manifest)
    save_manifest(output, manifest)
    verify_feature_contract(output, manifest)
    write_json(
        receipt_path,
        {"identity": identity, "manifest_sha256": digest(output / "manifest.json")},
    )
    return output
