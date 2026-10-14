"""Real-crop bf16 cache/batch versus singleton encoder probability comparison.

Uses completed training-video crops and existing calibration checkpoints. It does
not compute test metrics or establish equivalence for unseen full sequences.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from poultry.common import digest, load_config, provenance, read_json, write_json
from poultry.data.store import load_manifest, load_sequence
from poultry.evaluation.inference import load_checkpoint, predict_sequence
from poultry.feature_extraction.encoders import FrozenEncoder, crop_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data/remote/features_research_dinov2_bf16")
    parser.add_argument("--prepared", default="data/remote/prepared_annotations")
    parser.add_argument("--raw-root", default="data/remote/full_raw/big-broiler")
    parser.add_argument("--weights", default="checkpoints/dinov2-small")
    parser.add_argument("--encoder", default="configs/encoders/dinov2_bf16.json")
    parser.add_argument("--stem")
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--checkpoint", nargs="+")
    parser.add_argument("--allow-calibration-weight-header", action="store_true",
                        help="Explicitly mark provisional calibration weight identity; never a final contract")
    parser.add_argument("--fresh-baseline", action="store_true",
                        help="Diagnostic: compare fresh batch/single precision; does not validate an existing cache")
    parser.add_argument("--disable-tf32", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--output", default="artifacts/environment/encoder_batch_single_parity.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cache, prepared = Path(args.cache), Path(args.prepared)
    manifest = load_manifest(prepared)
    state = read_json(cache / "extraction_state.json")
    completed = state["completed_videos"]
    stem = args.stem or next(stem for stem, rows in completed.items()
                             if all(row["split"] == "train" for row in rows))
    rows = completed[stem]
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Encoder precision diagnostic requires a training-only video")
    arrays, jobs = {}, defaultdict(list)
    for row in rows:
        if digest(cache / row["feature_file"]) != row["feature_sha256"]:
            raise ValueError("Completed cache feature checksum differs")
        if digest(cache / row["sequence_file"]) != row["sequence_sha256"]:
            raise ValueError("Completed cache annotation checksum differs")
        sid = row["sequence_id"]
        arrays[sid] = load_sequence(cache, row, features=True)
        for index, frame in enumerate(arrays[sid]["frame_indices"]):
            if arrays[sid]["crop_valid"][index]:
                jobs[int(frame) - manifest["data_config"]["frame_index_base"]].append((sid, index))
    cap = cv2.VideoCapture(str(Path(args.raw_root) / rows[0]["video_file"]))
    crops, locations = [], []
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open diagnostic training video")
        if abs(cap.get(cv2.CAP_PROP_FPS) - manifest["native_fps"]) > 0.01:
            raise ValueError("Video/annotation FPS differ")
        for frame in range(max(jobs) + 1):
            if not cap.grab():
                raise RuntimeError("Diagnostic video ended early")
            if frame not in jobs:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise RuntimeError("Cannot retrieve diagnostic video frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for sid, index in jobs[frame]:
                crops.append(crop_rgb(rgb, arrays[sid]["bboxes"][index],
                                      manifest["data_config"]["crop_margin"]))
                locations.append((sid, index))
                if len(crops) == args.batch_size:
                    break
            if len(crops) == args.batch_size:
                break
    finally:
        cap.release()
    if len(crops) != args.batch_size:
        raise ValueError("Not enough valid crops for a full extraction batch")
    encoder = FrozenEncoder(load_config(args.encoder), args.weights, "cuda")
    torch.cuda.reset_peak_memory_stats()
    batch = encoder(crops).cpu().numpy()
    single = np.stack([encoder([crop])[0].cpu().numpy() for crop in crops])
    encoder_peak = torch.cuda.max_memory_allocated()
    cached = np.stack([arrays[sid]["features"][index] for sid, index in locations])
    by_sid = defaultdict(dict)
    for position, (sid, index) in enumerate(locations):
        by_sid[sid][index] = position
    checkpoints = args.checkpoint or [str(Path("runs/calibration") / family / "best.pt")
                                     for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta")
                                     if (Path("runs/calibration") / family / "best.pt").is_file()]
    if not checkpoints:
        raise ValueError("A real calibration checkpoint is required for probability comparison")
    checks = []
    for checkpoint_path in checkpoints:
        model, checkpoint = load_checkpoint(checkpoint_path, "cuda", backend="reference")
        if checkpoint["input_dim"] != batch.shape[1]:
            raise ValueError("Calibration model and encoder feature dimension differ")
        header = checkpoint["feature_contract"]["weights_sha256"]
        provisional = (args.allow_calibration_weight_header and
                       header == "CALIBRATION_VERIFIED_PARTIAL_IDENTITY")
        encoder_matches = checkpoint["feature_contract"]["encoder"] == encoder.config
        if ((not encoder_matches and not (provisional and args.fresh_baseline)) or
                (header != encoder.weight_fingerprint and not provisional)):
            raise ValueError("Calibration checkpoint encoder contract differs")
        for sid, indices in by_sid.items():
            length = max(indices) + 1
            candidates = {}
            reference = batch if args.fresh_baseline else cached
            for name, vectors in (("cached", reference), ("batch", batch), ("single", single)):
                features = np.zeros((length, batch.shape[1]), dtype="float32")
                for index, position in indices.items():
                    features[index] = vectors[position]
                if name == "cached" and not args.fresh_baseline:
                    np.testing.assert_array_equal(features, arrays[sid]["features"][:length])
                # Every valid observation through this prefix must have been collected.
                if set(np.flatnonzero(arrays[sid]["crop_valid"][:length])) != set(indices):
                    raise AssertionError("Diagnostic track prefix has an uncollected valid observation")
                candidate_arrays = {"features": features,
                                    "timestamps": arrays[sid]["timestamps"][:length],
                                    "labels": arrays[sid]["labels"][:length]}
                candidates[name] = predict_sequence(model, candidate_arrays, manifest["sample_fps"])
            for name in ("batch", "single"):
                for head in candidates["cached"]:
                    expected, actual = candidates["cached"][head], candidates[name][head]
                    error = float(np.max(np.abs(actual - expected)))
                    checks.append({"checkpoint": checkpoint_path, "family": model.family,
                                   "checkpoint_weight_header": header,
                                   "provisional_calibration_weight_header": provisional,
                                   "checkpoint_encoder_contract_matches": encoder_matches,
                                   "sequence_id": sid, "frames": length, "head": head,
                                   "candidate_encoder_batch": args.batch_size if name == "batch" else 1,
                                   "max_probability_error": error,
                                   "label_agreement": float(np.mean(actual.argmax(-1) == expected.argmax(-1))),
                                   "passed": error <= args.tolerance})
    payload = {"purpose": "Real training-crop/calibration-checkpoint numerical diagnostic",
               "scope": "First full extraction batch; final full live comparison remains required",
               "reference_source": "fresh_encoder_batch" if args.fresh_baseline else "actual_feature_cache",
               "existing_cache_equivalence_validated": not args.fresh_baseline,
               "video_stem": stem, "split": "train", "crops": len(crops),
               "encoder": encoder.config, "weights_sha256": encoder.weight_fingerprint,
               "batch_size": args.batch_size, "singleton_batch_size": 1,
               "feature_max_abs_error_cache_vs_batch": float(np.max(np.abs(cached - batch))),
               "feature_max_abs_error_cache_vs_single": float(np.max(np.abs(cached - single))),
               "feature_max_abs_error_batch_vs_single": float(np.max(np.abs(batch - single))),
               "encoder_peak_gpu_allocated_bytes": encoder_peak,
               "tf32_disabled": args.disable_tf32,
               "probability_tolerance": args.tolerance,
               "checks": checks, "passed": all(row["passed"] for row in checks),
               "provenance": provenance()}
    write_json(args.output, payload)
    print("encoder batch/single probability comparison", payload["passed"],
          "max feature difference", payload["feature_max_abs_error_cache_vs_single"],
          "max probability difference", max(row["max_probability_error"] for row in checks), flush=True)
    if not payload["passed"]:
        raise AssertionError("Real encoder batch/single probabilities exceed the explicit tolerance")


if __name__ == "__main__":
    main()
