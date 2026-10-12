"""Tiny deterministic generated fixtures, explicitly marked as non-research data."""

import csv
from pathlib import Path

import numpy as np

from poultry.common import digest, load_config
from poultry.data.store import load_sequence, save_manifest, preparation_hash, feature_content_hash
from poultry.preprocessing.prepare import prepare


def synthetic_cache(output, seed=0):
    output = Path(output)
    raw, prepared = output / "raw_fixture", output / "features"
    (raw / "annotations").mkdir(parents=True, exist_ok=True)
    for video in range(3):
        path = raw / "annotations" / f"{video:03d}_2_29_1920_001_1_05.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "frame",
                    "track",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "actions_ground",
                    "postures_ground",
                ],
            )
            writer.writeheader()
            for frame in range(40):
                action = "Eat" if (frame // 8) % 2 == 0 else "Drink"
                if 17 <= frame < 20:
                    action = "Out_Of_Sight"
                writer.writerow(
                    {
                        "frame": frame,
                        "track": 1,
                        "x1": 0.1,
                        "y1": 0.1,
                        "x2": 0.6,
                        "y2": 0.6,
                        "actions_ground": action,
                        "postures_ground": "Standing" if frame < 20 else "Lying",
                    }
                )
    config = load_config("configs/data.json")
    config.update(
        native_fps=5, sample_fps=5, min_sequence_seconds=1, dataset_version="SYNTHETIC_CPU_FIXTURE"
    )
    config["split"]["protocol"] = "group"
    manifest = prepare(
        raw, prepared, config, load_config("configs/labels.json"), require_videos=False
    )
    (prepared / "features").mkdir()
    rng = np.random.default_rng(seed)
    for row in manifest["sequences"]:
        arrays = load_sequence(prepared, row)
        features = rng.normal(0, 0.05, (len(arrays["labels"]), 8)).astype(np.float32)
        features[np.arange(len(features)), arrays["labels"]] += 2
        row["feature_file"] = f"features/{row['sequence_id']}.npy"
        np.save(prepared / row["feature_file"], features)
        row["feature_sha256"] = digest(prepared / row["feature_file"])
    manifest["feature_contract"] = {
        "preparation_hash": preparation_hash(manifest),
        "feature_content_hash": feature_content_hash(manifest),
        "encoder": {"model": "SYNTHETIC_ONE_HOT_FIXTURE", "feature_dim": 8},
        "weights_sha256": "NO_PRETRAINED_WEIGHTS",
        "label_schema_sha256": digest(prepared / "label_schema.json"),
        "sample_fps": 5,
        "source_fingerprint": manifest["source_fingerprint"],
        "crop_margin": 0.2,
        "warning": "Generated fixture; not Big Broiler accuracy or real encoder features",
    }
    save_manifest(prepared, manifest)
    return prepared
