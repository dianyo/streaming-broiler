"""Decode -> frozen crop encoder -> per-bird state; write predictions incrementally."""

import csv
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from poultry.common import provenance, read_json, write_json
from poultry.data.store import load_manifest, load_sequence
from poultry.deployment.benchmark import synchronize
from poultry.deployment.streaming import StreamingPredictor
from poultry.feature_extraction.encoders import FrozenEncoder, crop_rgb, encoder_precision


@encoder_precision(False)
def infer_video(
    prepared,
    output,
    model,
    checkpoint,
    encoder_config,
    weights,
    raw_root=None,
    video_stem=None,
    hardware_label=None,
):
    import cv2

    prepared, output = Path(prepared), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Live output must be empty")
    manifest = load_manifest(prepared)
    raw_root = Path(raw_root or manifest["raw_root"])
    if read_json(prepared / "label_schema.json") != checkpoint["label_schema"]:
        raise ValueError("Live taxonomy differs from checkpoint")
    device = next(model.parameters()).device
    encoder = FrozenEncoder(encoder_config, weights, device)
    contract = checkpoint["feature_contract"]
    if (
        contract["encoder"] != encoder_config
        or contract["weights_sha256"] != encoder.weight_fingerprint
    ):
        raise ValueError("Live encoder config/weights differ from training features")
    if (
        manifest["sample_fps"] != contract["sample_fps"]
        or manifest["data_config"]["crop_margin"] != contract["crop_margin"]
    ):
        raise ValueError("Live sampling/crop policy differs from training")
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir()
    groups = defaultdict(list)
    for row in manifest["sequences"]:
        if row["split"] == "test" and (video_stem is None or row["video_stem"] == video_stem):
            groups[row["video_stem"]].append(row)
    if not groups:
        raise ValueError("No matching test videos")
    engine = StreamingPredictor(model, manifest["sample_fps"])
    encoder([np.zeros((224, 224, 3), dtype=np.uint8)])
    for i in range(10):
        engine.update("warmup", torch.zeros(checkpoint["input_dim"], device=device), float(i))
    engine.reset()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sampled, encoded, heads, decoded = [], [], [], []
    state_max, observations = 0, 0
    peak_tracks, peak_frame_observations = 0, 0
    started = time.time()
    for stem, rows in groups.items():
        jobs, arrays, handles, writers = defaultdict(list), {}, {}, {}
        for row in rows:
            sid = row["sequence_id"]
            arrays[sid] = load_sequence(prepared, row)
            handles[sid] = (output / "predictions" / f"{sid}.csv").open("w", newline="")
            writers[sid] = csv.DictWriter(
                handles[sid], fieldnames=["frame_index", "timestamp", "prediction", "probabilities"]
            )
            writers[sid].writeheader()
            for i, frame in enumerate(arrays[sid]["frame_indices"]):
                jobs[int(frame) - manifest["data_config"]["frame_index_base"]].append((sid, i))
        cap = cv2.VideoCapture(str(raw_root / rows[0]["video_file"]))
        try:
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - manifest["native_fps"]) > 0.01:
                raise ValueError(f"Cannot open {stem} with expected FPS")
            for frame in range(max(jobs) + 1):
                start = time.perf_counter()
                ok, bgr = cap.read()
                decoded.append((time.perf_counter() - start) * 1000)
                if not ok:
                    raise RuntimeError(f"Video ended before label frame {frame}")
                if frame not in jobs:
                    continue
                peak_frame_observations = max(peak_frame_observations, len(jobs[frame]))
                synchronize(device)
                start = time.perf_counter()
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                locations, crops, features = [], [], {}
                for sid, i in jobs[frame]:
                    if arrays[sid]["crop_valid"][i]:
                        crops.append(
                            crop_rgb(
                                rgb,
                                arrays[sid]["bboxes"][i],
                                manifest["data_config"]["crop_margin"],
                            )
                        )
                        locations.append((sid, i))
                    else:
                        features[(sid, i)] = torch.zeros(checkpoint["input_dim"], device=device)
                encoder_start = time.perf_counter()
                if crops:
                    features.update(zip(locations, encoder(crops)))
                synchronize(device)
                encoded.append((time.perf_counter() - encoder_start) * 1000)
                for sid, i in jobs[frame]:
                    synchronize(device)
                    head_start = time.perf_counter()
                    result = engine.update(
                        sid, features[(sid, i)], float(arrays[sid]["timestamps"][i])
                    )
                    synchronize(device)
                    heads.append((time.perf_counter() - head_start) * 1000)
                    probability = result["actions"].softmax(-1).float().cpu().numpy()
                    writers[sid].writerow(
                        {
                            "frame_index": int(arrays[sid]["frame_indices"][i]),
                            "timestamp": float(arrays[sid]["timestamps"][i]),
                            "prediction": int(probability.argmax()),
                            "probabilities": json.dumps(probability.tolist()),
                        }
                    )
                    state_max = max(state_max, engine.memory_bytes())
                    peak_tracks = max(peak_tracks, len(engine.tracks))
                    observations += 1
                    if i == len(arrays[sid]["labels"]) - 1:
                        engine.reset(sid)
                sampled.append((time.perf_counter() - start) * 1000)
        finally:
            cap.release()
            for handle in handles.values():
                handle.close()
        engine.reset()
    ended = time.time()

    def summary(values):
        return {
            "mean_ms": float(np.mean(values)),
            "p50_ms": float(np.quantile(values, 0.5)),
            "p95_ms": float(np.quantile(values, 0.95)),
        }

    stats = {
        "scope": "end_to_end_provided_tracks",
        "selected_track_scope": "test_split_provided_tracks",
        "selected_sequence_count": sum(len(rows) for rows in groups.values()),
        "selected_video_stems": sorted(groups),
        "mean_observations_per_sampled_frame": observations / len(sampled),
        "peak_observations_per_sampled_frame": peak_frame_observations,
        "peak_concurrent_temporal_tracks": peak_tracks,
        "hardware_label": hardware_label,
        "sample_fps": manifest["sample_fps"],
        "bird_observations": observations,
        "bird_observations_per_second": observations / (ended - started),
        "sampled_video_frames_per_second": len(sampled) / (ended - started),
        "full_elapsed_seconds": ended - started,
        "full_mean_ms_per_bird_observation": (ended - started) * 1000 / observations,
        "frame_encoder_and_all_heads_per_sampled_video_frame": summary(sampled),
        "encoder_batch": summary(encoded),
        "temporal_head_per_bird": summary(heads),
        "decode_per_native_frame": summary(decoded),
        "peak_active_temporal_state_bytes": state_max,
        "peak_process_rss_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024)
        ),
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None,
        "interval_start_unix": started,
        "interval_end_unix": ended,
        "model": model.description(),
        "temporal_head_execution": {
            "api": "StreamingPredictor.update", "observations_per_update": 1,
            "input_dtype": "float32", "autocast_enabled": torch.is_autocast_enabled(device.type),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "scan": "pytorch_reference_one_frame_recurrence"
                if model.family in {"mamba2", "gated_delta"} else "pytorch",
        },
        "provenance": provenance(),
        "power_watts": None,
        "energy_joules_per_frame": None,
        "timing_notes": "Full elapsed includes decode and prediction writes. Sampled-frame latency excludes decode. FPS pertains only to the selected test-track subset. Provided tracks; detector/tracker excluded.",
    }
    write_json(output / "live_profile.json", stats)
    return stats


def compare_predictions(reference, candidate, output, tolerance=1e-3):
    reference, candidate = Path(reference), Path(candidate)
    evaluation = read_json(reference / "evaluation.json")
    rows = []
    acceptance_rule = (
        "max_probability_error <= tolerance; label agreement is reported separately "
        "and does not determine numerical acceptance"
    )
    for row in evaluation["sequences"]:
        sid = row["sequence_id"]
        with np.load(reference / row["prediction_file"], allow_pickle=False) as f:
            r = {key: f[key] for key in f.files}
        npz = candidate / "predictions" / f"{sid}.npz"
        csv_path = candidate / "predictions" / f"{sid}.csv"
        if npz.is_file():
            with np.load(npz, allow_pickle=False) as f:
                probabilities, frames = f["probabilities"], f["frame_indices"]
        elif csv_path.is_file():
            with csv_path.open() as f:
                data = list(csv.DictReader(f))
            probabilities = np.array([json.loads(value["probabilities"]) for value in data])
            frames = np.array([int(value["frame_index"]) for value in data])
        else:
            continue
        if probabilities.shape != r["probabilities"].shape or not np.array_equal(
            frames, r["frame_indices"]
        ):
            raise ValueError(f"Prediction alignment mismatch for {sid}")
        error = float(np.max(np.abs(probabilities - r["probabilities"])))
        changed = probabilities.argmax(-1) != r["predicted"]
        sorted_reference = np.sort(r["probabilities"], axis=-1)
        margins = (sorted_reference[:, -1] - sorted_reference[:, -2]
                   if sorted_reference.shape[-1] > 1 else np.ones(len(changed)))
        changed_count = int(changed.sum())
        rows.append(
            {
                "sequence_id": sid,
                "max_probability_error": error,
                "label_agreement": float(np.mean(~changed)),
                "n_observations": len(changed),
                "decision_equivalent": changed_count == 0,
                "n_changed_decisions": changed_count,
                "max_ref_margin_among_changes": float(margins[changed].max())
                    if changed_count else None,
                "acceptance_rule": acceptance_rule,
                "passes_tolerance": error <= tolerance,
            }
        )
    if not rows:
        raise ValueError("No matching sequences")
    result = {
        "sequences": rows,
        "tolerance": tolerance,
        "passes": all(row["passes_tolerance"] for row in rows),
        "acceptance_rule": acceptance_rule,
        "decision_equivalent": all(row["decision_equivalent"] for row in rows),
        "n_changed_decisions": sum(row["n_changed_decisions"] for row in rows),
        "label_agreement": 1 - sum(row["n_changed_decisions"] for row in rows)
            / sum(row["n_observations"] for row in rows),
        "max_ref_margin_among_changes": max(
            (row["max_ref_margin_among_changes"] for row in rows
             if row["max_ref_margin_among_changes"] is not None), default=None),
        "matched_sequences": len(rows),
        "reference_sequences": len(evaluation["sequences"]),
    }
    write_json(output, result)
    return result
