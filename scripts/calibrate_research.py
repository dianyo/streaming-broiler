#!/usr/bin/env python3
"""Time complete real train/validation sequences without inspecting test targets."""
import argparse
import copy
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from poultry.common import digest, load_config, read_json, write_json
from poultry.data.store import feature_content_hash, preparation_hash, save_manifest
from poultry.training.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--partial-features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--spec", default="configs/experiments/research_core.json")
    args = parser.parse_args()
    prepared, partial, output = map(Path, (args.prepared, args.partial_features, args.output))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Calibration requires fresh output")
    manifest = read_json(prepared / "manifest.json")
    state = read_json(partial / "extraction_state.json")
    inventory = {r["sequence_id"]: r for r in manifest["sequences"]}
    rows = [r for group in state["completed_videos"].values() for r in group
            if r["split"] in {"train", "val"}]
    chosen = []
    for split, count in (("train", 4), ("val", 2)):
        members = sorted((r for r in rows if r["split"] == split), key=lambda r: r["num_frames"])
        if len(members) < count * 2:
            raise ValueError(f"Not enough complete {split} sequences")
        # Entire longest and shortest sequences, chosen solely by lengths and split.
        chosen.extend(members[:count] + members[-count:])
    cache = output / "features"
    for directory in ("features", "sequences"):
        (cache / directory).mkdir(parents=True)
    for name in ("label_schema.json", "filtering_report.json"):
        shutil.copy2(prepared / name, cache / name)
    for row in chosen:
        if row["sequence_sha256"] != inventory[row["sequence_id"]]["sequence_sha256"]:
            raise ValueError("Partial annotation differs from prepared source")
        for key, hash_key in (("feature_file", "feature_sha256"),
                              ("sequence_file", "sequence_sha256")):
            source, target = partial / row[key], cache / row[key]
            if digest(source) != row[hash_key]:
                raise ValueError(f"Partial cache checksum mismatch: {source}")
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    encoder = load_config("configs/encoders/dinov2_bf16.json")
    manifest["sequences"] = chosen
    manifest["calibration"] = {"test_untouched": True, "source_identity": state["identity"],
                               "selection": "shortest/longest complete train/val sequences"}
    manifest["feature_contract"] = {
        "preparation_hash": preparation_hash(manifest),
        "feature_content_hash": feature_content_hash(manifest),
        "encoder": encoder, "weights_sha256": "CALIBRATION_VERIFIED_PARTIAL_IDENTITY",
        "sample_fps": manifest["sample_fps"],
        "label_schema_sha256": digest(cache / "label_schema.json"),
        "source_fingerprint": manifest["source_fingerprint"],
        "crop_margin": manifest["data_config"]["crop_margin"],
        "dtype": "float32", "missing_crop_feature": "zero_vector",
        "calibration_only": True,
    }
    save_manifest(cache, manifest)
    spec = load_config(args.spec)
    timings = []
    for family, path in spec["models"].items():
        config = copy.deepcopy(load_config(path))
        config["training"].update(spec["training"])
        config["training"].update(epochs=1, patience=0, seed=0)
        config["observability"] = {"run_name": f"_calibration/{family}"}
        destination = output / family
        write_json(output / "configs" / f"{family}.json", config)
        train(cache, destination, config, "cuda")
        history = read_json(destination / "history.json")
        timings.append({"family": family, "epoch": history[0]})
        write_json(output / "timing.json", {
            "scientific_role": "Validation-only runtime calibration, never final accuracy",
            "selection": manifest["calibration"],
            "frames": {split: sum(r["num_frames"] for r in chosen if r["split"] == split)
                       for split in ("train", "val")},
            "sequences": {split: sum(r["split"] == split for r in chosen)
                          for split in ("train", "val")},
            "measurements": timings,
        })


if __name__ == "__main__":
    main()
