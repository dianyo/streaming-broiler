from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from poultry.common import digest, provenance
from poultry.data.store import (
    load_manifest,
    load_sequence,
    save_manifest,
    preparation_hash,
    feature_content_hash,
)
from poultry.feature_extraction.encoders import FrozenEncoder, crop_rgb


def extract(
    prepared_root, output, encoder_config, weights, raw_root=None, device="cuda", batch_size=64
):
    import cv2

    prepared_root, output = Path(prepared_root), Path(output)
    manifest = load_manifest(prepared_root)
    raw_root = Path(raw_root or manifest["raw_root"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Refusing to mix feature caches in {output}; select a fresh output directory"
        )
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    encoder = FrozenEncoder(encoder_config, weights, device)
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("sequences", "features"):
        (output / folder).mkdir()
    for name in ("label_schema.json", "filtering_report.json"):
        shutil.copy2(prepared_root / name, output / name)
    grouped = defaultdict(list)
    for row in manifest["sequences"]:
        grouped[row["video_stem"]].append(dict(row))
    complete = []
    for stem, rows in grouped.items():
        jobs = defaultdict(list)
        arrays, maps = {}, {}
        for row in rows:
            seq_id = row["sequence_id"]
            shutil.copy2(prepared_root / row["sequence_file"], output / row["sequence_file"])
            arrays[seq_id] = load_sequence(prepared_root, row)
            row["feature_file"] = f"features/{seq_id}.npy"
            maps[seq_id] = np.lib.format.open_memmap(
                output / row["feature_file"],
                mode="w+",
                dtype=np.float32,
                shape=(row["num_frames"], encoder_config["feature_dim"]),
            )
            for i, frame in enumerate(arrays[seq_id]["frame_indices"]):
                jobs[int(frame) - manifest["data_config"]["frame_index_base"]].append((seq_id, i))
        cap = cv2.VideoCapture(str(raw_root / rows[0]["video_file"]))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open {stem}")
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if abs(video_fps - manifest["native_fps"]) > 0.01:
                raise ValueError(
                    f"{stem}: video FPS {video_fps} differs from annotation FPS {manifest['native_fps']}"
                )
            pending, locations = [], []

            def flush():
                if pending:
                    values = encoder(pending).cpu().numpy()
                    for (sid, index), value in zip(locations, values):
                        maps[sid][index] = value
                    pending.clear()
                    locations.clear()

            last = max(jobs)
            processed = 0
            for frame_index in range(last + 1):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(
                        f"{stem}: video ended at frame {frame_index}, expected labels through {last}"
                    )
                if frame_index not in jobs:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for sid, i in jobs[frame_index]:
                    seq = arrays[sid]
                    if seq["crop_valid"][i]:
                        pending.append(
                            crop_rgb(rgb, seq["bboxes"][i], manifest["data_config"]["crop_margin"])
                        )
                        locations.append((sid, i))
                        if len(pending) >= batch_size:
                            flush()
                    else:
                        maps[sid][i] = (
                            0  # Identical missing-observation feature for every architecture.
                        )
                    processed += 1
            flush()
            if processed != sum(r["num_frames"] for r in rows):
                raise RuntimeError("Feature/label alignment check failed")
        finally:
            cap.release()
        for row in rows:
            maps[row["sequence_id"]].flush()
            row["feature_sha256"] = digest(output / row["feature_file"])
            complete.append(row)
        maps.clear()
        arrays.clear()
        print(f"Extracted {stem}: {sum(r['num_frames'] for r in rows)} crops", flush=True)
    manifest["sequences"] = complete
    manifest["feature_contract"] = {
        "preparation_hash": preparation_hash(manifest),
        "feature_content_hash": feature_content_hash(manifest),
        "encoder": encoder_config,
        "weights_sha256": encoder.weight_fingerprint,
        "sample_fps": manifest["sample_fps"],
        "crop_margin": manifest["data_config"]["crop_margin"],
        "label_schema_sha256": digest(output / "label_schema.json"),
        "source_fingerprint": manifest["source_fingerprint"],
        "preprocess": "RGB; fixed bbox margin; direct bilinear antialiased resize; explicit normalization",
        "missing_crop_feature": "zero_vector",
        "dtype": "float32",
    }
    manifest["extraction_provenance"] = provenance(encoder_config)
    save_manifest(output, manifest)
    return manifest
