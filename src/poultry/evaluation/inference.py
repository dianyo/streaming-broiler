from __future__ import annotations

from pathlib import Path
import time
import hashlib
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from poultry.common import fingerprint, provenance, read_json, tree_map, write_json
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.data.labels import out_of_sight_ids
from poultry.deployment.streaming import StreamingPredictor
from poultry.evaluation.metrics import TASMetrics
from poultry.models.temporal import build_model
from poultry.feature_extraction.encoders import encoder_precision


def _assert_state_close(actual, expected, atol, rtol):
    if torch.is_tensor(actual):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    elif isinstance(actual, dict):
        for key in actual:
            _assert_state_close(actual[key], expected[key], atol, rtol)
    elif isinstance(actual, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            _assert_state_close(a, b, atol, rtol)
    elif actual != expected:
        raise AssertionError("Chunked and step state differ")


@torch.inference_mode()
@encoder_precision(False)
def check_chunked_equivalence(model, features, chunk_size, atol=2e-4, rtol=2e-4):
    """Check logits, probabilities, decisions and carried state against causal steps.

    This is an accuracy check. Neither execution path here measures deployment latency.
    The caller supplies enough observations to cross context/chunk boundaries.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Evaluation chunk_size must be a positive integer")
    if len(features) == 0:
        raise ValueError("Chunk parity requires nonempty features")
    model.eval()
    device = next(model.parameters()).device
    x = torch.as_tensor(np.array(features, copy=True), dtype=torch.float32, device=device)[None]
    step_state, chunk_state = None, None
    steps, chunks = {}, {}
    for i in range(x.shape[1]):
        result, step_state = model.step(x[:, i], step_state)
        for key, value in result.items():
            steps.setdefault(key, []).append(value[:, None])
    for start in range(0, x.shape[1], chunk_size):
        result, chunk_state = model(x[:, start : start + chunk_size], chunk_state, True)
        for key, value in result.items():
            chunks.setdefault(key, []).append(value)
    errors = {}
    for key in steps:
        expected, actual = torch.cat(steps[key], 1).float(), torch.cat(chunks[key], 1).float()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual.softmax(-1), expected.softmax(-1), atol=atol, rtol=rtol)
        if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
            raise AssertionError(f"Chunked accuracy evaluation changes {key} decisions")
        errors[key] = float((actual - expected).abs().max())
    _assert_state_close(chunk_state, step_state, atol, rtol)
    return {"passed": True, "frames": x.shape[1], "max_logit_error": errors,
            "atol": atol, "rtol": rtol, "decision_agreement": 1.0}


@torch.inference_mode()
def _predict_chunks(model, arrays, chunk_size):
    _validate_sequence(arrays)
    features = np.asarray(arrays["features"])
    device = next(model.parameters()).device
    state, output = None, {}
    for start in range(0, len(features), chunk_size):
        x = torch.as_tensor(np.array(features[start : start + chunk_size], copy=True),
                            dtype=torch.float32, device=device)[None]
        result, state = model(x, state, return_state=True)
        for key, values in result.items():
            output.setdefault(key, []).append(values[0].float().softmax(-1).cpu().numpy())
    return {key: np.concatenate(values) for key, values in output.items()}


@torch.inference_mode()
def _predict_batched_chunks(model, members, chunk_size):
    """Batch independent tracks; trailing padding never contributes predictions."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Evaluation chunk_size must be a positive integer")
    if not members:
        raise ValueError("Sequence batch must be nonempty")
    for arrays in members:
        _validate_sequence(arrays)
    features = [np.asarray(arrays["features"]) for arrays in members]
    lengths = [len(values) for values in features]
    feature_dim = features[0].shape[1]
    if any(values.shape[1] != feature_dim for values in features):
        raise ValueError("Batched sequences must have the same feature dimension")
    device = next(model.parameters()).device
    state = None
    output = [{} for _ in members]
    for start in range(0, max(lengths), chunk_size):
        width = min(chunk_size, max(lengths) - start)
        values = np.zeros((len(members), width, feature_dim), dtype=np.float32)
        active = []
        for index, sequence in enumerate(features):
            count = max(0, min(width, len(sequence) - start))
            active.append(count)
            if count:
                values[index, :count] = sequence[start : start + count]
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        result, state = model(x, state, return_state=True)
        for key, logits in result.items():
            probabilities = logits.float().softmax(-1).cpu().numpy()
            for index, count in enumerate(active):
                if count:
                    output[index].setdefault(key, []).append(probabilities[index, :count])
    return [
        {key: np.concatenate(parts) for key, parts in sequence.items()}
        for sequence in output
    ]


@torch.inference_mode()
@encoder_precision(False)
def check_sequence_batch_equivalence(model, members, chunk_size, atol=2e-4, rtol=2e-4):
    """Verify padded independent-track batching against one-track causal chunks."""
    if not members:
        raise ValueError("Sequence batch must be nonempty")
    step_parity = check_chunked_equivalence(
        model, np.asarray(members[0]["features"]), chunk_size, atol, rtol
    )
    actual = _predict_batched_chunks(model, members, chunk_size)
    expected = [_predict_chunks(model, arrays, chunk_size) for arrays in members]
    errors = {}
    for index, (batched, separate) in enumerate(zip(actual, expected, strict=True)):
        for key in separate:
            torch.testing.assert_close(
                torch.as_tensor(batched[key]),
                torch.as_tensor(separate[key]),
                atol=atol,
                rtol=rtol,
            )
            if not np.array_equal(batched[key].argmax(-1), separate[key].argmax(-1)):
                raise AssertionError(f"Sequence batching changes {key} decisions for member {index}")
            errors[key] = max(
                errors.get(key, 0.0),
                float(np.max(np.abs(batched[key] - separate[key]))),
            )
    return {
        "passed": True,
        "members": len(members),
        "lengths": [len(arrays["features"]) for arrays in members],
        "max_probability_error": errors,
        "atol": atol,
        "rtol": rtol,
        "decision_agreement": 1.0,
        "single_sequence_step_parity": step_parity,
        "tracks_are_independent": True,
        "padding": "trailing only; padded outputs discarded",
    }


def _validate_sequence(arrays, timestamp_resets=()):
    features = np.asarray(arrays["features"])
    timestamps = np.asarray(arrays["timestamps"])
    if features.ndim != 2 or not len(features) or len(features) != len(timestamps):
        raise ValueError("Sequence requires nonempty features and matching timestamps")
    if not np.isfinite(features).all():
        raise ValueError("Streaming input must contain finite feature vectors")
    permitted = np.zeros(max(0, len(timestamps) - 1), dtype=bool)
    for index in timestamp_resets:
        if 0 < index < len(timestamps):
            permitted[index - 1] = True
    if not np.isfinite(timestamps).all() or np.any((np.diff(timestamps) <= 0) & ~permitted):
        raise ValueError("Timestamps must strictly increase within a track")


@torch.inference_mode()
def _predict_replay_chunks(model, arrays, batch_size, window, probabilities=True):
    """Independent exact windows; right padding cannot affect earlier causal outputs."""
    _validate_sequence(arrays)
    features = np.asarray(arrays["features"])
    device = next(model.parameters()).device
    output = {}
    for start in range(0, len(features), batch_size):
        ends = np.arange(start, min(start + batch_size, len(features)))
        lengths = np.minimum(ends + 1, window)
        # Prefix windows start at zero. Padding is exclusively AFTER their selected output.
        offsets = np.arange(min(window, int(lengths.max())))
        indices = np.maximum(0, ends - window + 1)[:, None] + offsets[None]
        valid = offsets[None] < lengths[:, None]
        values = features[np.minimum(indices, len(features) - 1)].copy()
        values[~valid] = 0
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        result = model(x)
        last = torch.as_tensor(lengths - 1, device=device)
        rows = torch.arange(len(ends), device=device)
        for key, values in result.items():
            chosen = values[rows, last].float()
            if probabilities:
                chosen = chosen.softmax(-1)
            output.setdefault(key, []).append(chosen.cpu().numpy())
    return {key: np.concatenate(values) for key, values in output.items()}


@torch.inference_mode()
@encoder_precision(False)
def check_replay_equivalence(model, arrays, batch_size, window, every_frame=False):
    """Compare independent batched windows to exact original full-window replay."""
    model.eval()
    actual = _predict_replay_chunks(model, arrays, batch_size, window, probabilities=False)
    length = len(arrays["features"])
    indices = (range(length) if every_frame else
               sorted({0, min(window - 1, length - 1), min(window, length - 1), length - 1}))
    device = next(model.parameters()).device
    errors = {key: 0.0 for key in actual}
    for index in indices:
        features = np.array(arrays["features"][max(0, index - window + 1):index + 1], copy=True)
        expected = model(torch.as_tensor(features, dtype=torch.float32, device=device)[None])
        for key in actual:
            a = torch.as_tensor(actual[key][index], device=device)
            b = expected[key][0, -1].float()
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
            torch.testing.assert_close(a.softmax(-1), b.softmax(-1), atol=2e-4, rtol=2e-4)
            if not torch.equal(a.argmax(-1), b.argmax(-1)):
                raise AssertionError(f"Batched replay changes {key} decisions")
            errors[key] = max(errors[key], float((a - b).abs().max()))
    return {"passed": True, "frames": length, "checked_frame_indices": list(indices),
            "window_steps": window, "max_logit_error": errors,
            "atol": 2e-4, "rtol": 2e-4, "decision_agreement": 1.0,
            "windows_reset_independently": True}


def _reset_spans(arrays, engine, track, oracle_seconds=None, occlusion_ids=(), return_track_resets=False):
    """Exact reset schedule, including oracle track resets that re-seed RNG/counters."""
    if oracle_seconds is not None and not occlusion_ids:
        raise ValueError("Occlusion-reset ablation requires an Out_of_sight class")
    stable = int(hashlib.sha256(str(track).encode()).hexdigest()[:8], 16)
    seed = engine.protocol.get("seed", 0) + stable
    rng, step, occlusion_start = random.Random(seed), 0, None
    starts = {0}
    track_resets = []
    for i, timestamp in enumerate(arrays["timestamps"]):
        oracle_reset = False
        if oracle_seconds is not None:
            if arrays["labels"][i] in occlusion_ids:
                if occlusion_start is None:
                    occlusion_start = timestamp
            elif occlusion_start is not None:
                oracle_reset = timestamp - occlusion_start >= oracle_seconds
                occlusion_start = None
        if oracle_reset:
            starts.add(i)
            track_resets.append(i)
            rng, step = random.Random(seed), 0
        if engine.mode == "periodic_reset" and step % engine.window == 0:
            starts.add(i)
        if engine.mode == "random_reset" and rng.random() < engine.protocol.get("probability", 0.01):
            starts.add(i)
        step += 1
    boundaries = sorted(starts) + [len(arrays["timestamps"])]
    spans = list(zip(boundaries[:-1], boundaries[1:]))
    return (spans, track_resets) if return_track_resets else spans


@torch.inference_mode()
def _predict_reset_chunks(model, arrays, spans, chunk_size, probabilities=True, timestamp_resets=()):
    """Batch independent equal-length reset spans, carrying state inside each span.

    Grouping by length avoids padded states: every retained final state corresponds
    to an actual observation. The last chronological span's state is returned.
    """
    _validate_sequence(arrays, timestamp_resets)
    features = np.asarray(arrays["features"])
    device = next(model.parameters()).device
    grouped = defaultdict(list)
    for start, end in spans:
        grouped[end - start].append(start)
    output, final_state = {}, None
    last_start = spans[-1][0]
    for length, starts in grouped.items():
        for batch_start in range(0, len(starts), chunk_size):
            selected = np.asarray(starts[batch_start : batch_start + chunk_size])
            state = None
            for offset in range(0, length, chunk_size):
                indices = selected[:, None] + np.arange(offset, min(offset + chunk_size, length))[None]
                x = torch.as_tensor(np.array(features[indices], copy=True),
                                    dtype=torch.float32, device=device)
                result, state = model(x, state, return_state=True)
                for key, values in result.items():
                    values = values.float()
                    if probabilities:
                        values = values.softmax(-1)
                    if key not in output:
                        output[key] = np.empty((len(features), values.shape[-1]), dtype=np.float32)
                    output[key][indices.reshape(-1)] = values.cpu().numpy().reshape(-1, values.shape[-1])
            if last_start in selected:
                row = int(np.flatnonzero(selected == last_start)[0])
                final_state = tree_map(lambda tensor: tensor[row : row + 1].clone(), state)
    return output, final_state


@torch.inference_mode()
@encoder_precision(False)
def check_segmented_equivalence(model, arrays, fps, protocol, track, chunk_size,
                                oracle_seconds=None, occlusion_ids=()):
    """Compare all logits/decisions and the last actual state to the original step API."""
    engine = StreamingPredictor(model, fps, protocol)
    spans, track_resets = _reset_spans(arrays, engine, track, oracle_seconds, occlusion_ids, True)
    actual, actual_state = _predict_reset_chunks(model, arrays, spans, chunk_size, probabilities=False,
                                               timestamp_resets=track_resets)
    device = next(model.parameters()).device
    x = torch.as_tensor(np.array(arrays["features"], copy=True), dtype=torch.float32, device=device)
    expected, occlusion_start = {}, None
    # Intentionally retain the original update/oracle loop as an independent reference.
    for i, timestamp in enumerate(arrays["timestamps"]):
        reset = False
        if oracle_seconds is not None:
            if not occlusion_ids:
                raise ValueError("Occlusion-reset ablation requires an Out_of_sight class")
            if arrays["labels"][i] in occlusion_ids:
                if occlusion_start is None:
                    occlusion_start = timestamp
            elif occlusion_start is not None:
                reset = timestamp - occlusion_start >= oracle_seconds
                occlusion_start = None
        result = engine.update(track, x[i], float(timestamp), reset=reset)
        for key, value in result.items():
            expected.setdefault(key, []).append(value)
    errors = {}
    for key in expected:
        e = torch.stack(expected[key]).float()
        a = torch.as_tensor(actual[key], device=device)
        torch.testing.assert_close(a, e, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(a.softmax(-1), e.softmax(-1), atol=2e-4, rtol=2e-4)
        if not torch.equal(a.argmax(-1), e.argmax(-1)):
            raise AssertionError(f"Segmented {key} decisions differ from original reset protocol")
        errors[key] = float((a - e).abs().max())
    _assert_state_close(actual_state, engine.tracks[track]["state"], 2e-4, 2e-4)
    return {"passed": True, "frames": len(x), "span_boundaries": [list(span) for span in spans],
            "max_logit_error": errors, "atol": 2e-4, "rtol": 2e-4,
            "decision_agreement": 1.0, "final_state_checked": True,
            "equal_length_spans_batched_independently": True}


def load_checkpoint(path, device="cpu", backend=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_config = dict(checkpoint["model_config"])
    if backend is None and model_config["family"] in {"mamba2", "gated_delta"}:
        backend = "reference"
    if backend is not None:
        model_config["backend"] = backend
    schema = checkpoint["label_schema"]
    model = build_model(
        model_config,
        checkpoint["input_dim"],
        len(schema["actions"]),
        len(schema["postures"])
        if checkpoint["config"]["training"].get("posture_weight", 0) > 0
        else 0,
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
@encoder_precision(False)
def predict_sequence(
    model,
    arrays,
    fps,
    protocol=None,
    track="sequence",
    oracle_occlusion_reset_seconds=None,
    out_of_sight_id=None,
    chunk_size=None,
    validate_chunked=True,
):
    device = next(model.parameters()).device
    engine = StreamingPredictor(model, fps, protocol)
    occlusion_ids = (set(out_of_sight_id or []) if isinstance(out_of_sight_id, (list, tuple))
                     else ({out_of_sight_id} if out_of_sight_id is not None else set()))
    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("Evaluation chunk_size must be a positive integer")
        if engine.mode == "stream" and oracle_occlusion_reset_seconds is None:
            if validate_chunked:
                boundary = max(chunk_size + 1, model.config.get("max_context") or 0,
                               model.description().get("receptive_field_steps") or 0)
                check_chunked_equivalence(model, arrays["features"][:boundary + 1], chunk_size)
            return _predict_chunks(model, arrays, chunk_size)
        if engine.mode == "replay_window" and oracle_occlusion_reset_seconds is None:
            if validate_chunked:
                check_replay_equivalence(model, arrays, chunk_size, engine.window)
            return _predict_replay_chunks(model, arrays, chunk_size, engine.window)
        if engine.mode != "replay_window":
            if validate_chunked:
                check_segmented_equivalence(model, arrays, fps, protocol, track, chunk_size,
                                             oracle_occlusion_reset_seconds, occlusion_ids)
            spans, track_resets = _reset_spans(arrays, engine, track, oracle_occlusion_reset_seconds,
                                              occlusion_ids, True)
            return _predict_reset_chunks(model, arrays, spans, chunk_size,
                                         timestamp_resets=track_resets)[0]
    output = {"actions": []}
    if model.posture_head is not None:
        output["postures"] = []
    occlusion_start = None
    for i, timestamp in enumerate(arrays["timestamps"]):
        reset = False
        if oracle_occlusion_reset_seconds is not None:
            if not occlusion_ids:
                raise ValueError("Occlusion-reset ablation requires an Out_of_sight class")
            if arrays["labels"][i] in occlusion_ids:
                if occlusion_start is None:
                    occlusion_start = timestamp
            elif occlusion_start is not None:
                reset = timestamp - occlusion_start >= oracle_occlusion_reset_seconds
                occlusion_start = None
        feature = torch.as_tensor(
            np.array(arrays["features"][i], copy=True), device=device, dtype=torch.float32
        )
        result = engine.update(track, feature, float(timestamp), reset=reset)
        for key in output:
            output[key].append(result[key].float().softmax(-1).cpu().numpy())
    return {key: np.stack(values) for key, values in output.items()}


def evaluate_model(
    model,
    root,
    split="val",
    protocol=None,
    output=None,
    checkpoint=None,
    exclude_segments=(),
    oracle_occlusion_reset_seconds=None,
    chunk_size=None,
    sequence_batch_size=1,
):
    root = Path(root)
    if chunk_size is not None and (isinstance(chunk_size, bool)
                                  or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("Evaluation chunk_size must be a positive integer")
    if (isinstance(sequence_batch_size, bool) or not isinstance(sequence_batch_size, int)
            or sequence_batch_size < 1):
        raise ValueError("Evaluation sequence_batch_size must be a positive integer")
    manifest = load_manifest(root)
    schema = read_json(root / "label_schema.json")
    contract_hash = verify_feature_contract(root, manifest)
    if checkpoint:
        if (
            contract_hash != checkpoint["feature_contract_hash"]
            or schema != checkpoint["label_schema"]
        ):
            raise ValueError(
                "Checkpoint and features have different encoder, sampling, source, or taxonomy"
            )
        if fingerprint(manifest["split_definition"]) != checkpoint["split_hash"]:
            raise ValueError("Checkpoint split definition differs from evaluation dataset")
    selected = [r for r in manifest["sequences"] if r["split"] == split]
    if not selected:
        raise ValueError(f"No {split} sequences")
    if output is not None:
        output = Path(output)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Evaluation output already contains files: {output}")
        (output / "predictions").mkdir(parents=True)
    metrics = TASMetrics(len(schema["actions"]), exclude_segments)
    posture_metrics = (
        TASMetrics(len(schema["postures"])) if model.posture_head is not None else None
    )
    prediction_rows = {}
    started = time.perf_counter()
    mode = (protocol or {}).get("mode", "stream")
    if sequence_batch_size > 1 and (
        chunk_size is None or mode != "stream" or oracle_occlusion_reset_seconds is not None
    ):
        raise ValueError(
            "Sequence batching requires chunked normal-stream evaluation without oracle resets"
        )
    chunked = (chunk_size is not None and
               not (mode == "replay_window" and oracle_occlusion_reset_seconds is not None))
    parity = None
    total_frames = 0
    padding_frames, max_active_batch = 0, 1
    if sequence_batch_size > 1:
        ordered = sorted(selected, key=lambda row: (row["num_frames"], row["sequence_id"]))
        batches = [
            ordered[start : start + sequence_batch_size]
            for start in range(0, len(ordered), sequence_batch_size)
        ]
    else:
        batches = [[row] for row in selected]
    with tqdm(total=len(selected), desc=f"{model.family} Eval ({split})", unit="seq",
              file=sys.stderr, ascii=True, ncols=110, mininterval=2) as eval_progress:
        for rows in batches:
            members = [load_sequence(root, row, features=True) for row in rows]
            max_active_batch = max(max_active_batch, len(rows))
            padding_frames += len(rows) * max(len(arrays["features"]) for arrays in members) - sum(
                len(arrays["features"]) for arrays in members
            )
            if chunked and parity is None:
                # Initialize protocol overrides (including full-history attention) before checking.
                engine = StreamingPredictor(model, manifest["sample_fps"], protocol)
                boundary = max(chunk_size + 1, model.config.get("max_context") or 0,
                               model.description().get("receptive_field_steps") or 0)
                if sequence_batch_size > 1:
                    samples = [
                        {
                            "features": arrays["features"][: boundary + 1],
                            "timestamps": arrays["timestamps"][: boundary + 1],
                        }
                        for arrays in members[:3]
                    ]
                    parity = check_sequence_batch_equivalence(model, samples, chunk_size)
                elif mode == "replay_window":
                    parity = check_replay_equivalence(model, members[0], chunk_size, engine.window)
                elif mode == "stream" and oracle_occlusion_reset_seconds is None:
                    parity = check_chunked_equivalence(
                        model, members[0]["features"][: boundary + 1], chunk_size
                    )
                else:
                    parity = check_segmented_equivalence(
                        model, members[0], manifest["sample_fps"], protocol,
                        rows[0]["sequence_id"], chunk_size,
                        oracle_occlusion_reset_seconds, out_of_sight_ids(schema)
                    )
            if sequence_batch_size > 1:
                probabilities_batch = _predict_batched_chunks(model, members, chunk_size)
            else:
                probabilities_batch = [
                    predict_sequence(
                        model,
                        members[0],
                        manifest["sample_fps"],
                        protocol,
                        rows[0]["sequence_id"],
                        oracle_occlusion_reset_seconds,
                        out_of_sight_ids(schema),
                        chunk_size=chunk_size,
                        validate_chunked=False,
                    )
                ]
            for row, arrays, probabilities in zip(
                rows, members, probabilities_batch, strict=True
            ):
                total_frames += len(arrays["timestamps"])
                predicted = probabilities["actions"].argmax(-1)
                metrics.update(predicted, arrays["labels"], row["sequence_id"])
                if posture_metrics is not None:
                    posture_metrics.update(
                        probabilities["postures"].argmax(-1),
                        arrays["posture_labels"],
                        row["sequence_id"],
                    )
                if output is not None:
                    relative = f"predictions/{row['sequence_id']}.npz"
                    np.savez_compressed(
                        output / relative,
                        probabilities=probabilities["actions"],
                        predicted=predicted,
                        labels=arrays["labels"],
                        frame_indices=arrays["frame_indices"],
                        timestamps=arrays["timestamps"],
                        crop_valid=arrays["crop_valid"],
                        posture_labels=arrays["posture_labels"],
                        **(
                            {"posture_probabilities": probabilities["postures"]}
                            if "postures" in probabilities
                            else {}
                        ),
                    )
                    prediction_rows[row["sequence_id"]] = {
                        **row,
                        "prediction_file": relative,
                    }
            eval_progress.update(len(rows))
            eval_progress.set_postfix(frames=total_frames, batch=len(rows), refresh=False)
    always_reset = ((chunked and mode == "periodic_reset" and engine.window == 1)
                    or (mode == "random_reset" and (protocol or {}).get("probability", 0.01) == 1))
    native_used = chunked and ((mode == "replay_window" and engine.window > 1)
                              or (mode != "replay_window" and chunk_size > 1 and not always_reset))
    report = {
        "metrics": metrics.compute(),
        "posture_metrics": posture_metrics.compute() if posture_metrics else None,
        "split": split,
        "dataset_version": manifest["dataset_version"],
        "protocol": protocol or {"mode": "stream"},
        "accuracy_execution": {"path": ("batched_causal_stateful_chunks"
                                         if sequence_batch_size > 1 else
                                         "independent_replay_window_batches" if mode == "replay_window"
                                         else "causal_stateful_chunks" if mode == "stream" and
                                         oracle_occlusion_reset_seconds is None else
                                         "independent_reset_span_batches") if chunked else "per_frame_step",
                               "chunk_size": chunk_size if chunked else None,
                               "sequence_batch_size": sequence_batch_size,
                               "max_active_batch_sequences": max_active_batch,
                               "trailing_padding_frames": padding_frames,
                               "step_parity": parity, "frames": total_frames,
                               "wall_seconds": time.perf_counter() - started,
                               "cudnn_tf32": False,
                               "matmul_tf32": False,
                               "input_dtype": "float32",
                               "autocast_enabled": torch.is_autocast_enabled(
                                   next(model.parameters()).device.type),
                               "configured_chunk_backend": model.config.get("backend", "pytorch"),
                               "optimized_scan": (("chunk_gated_delta_rule" if
                                   torch.is_autocast_enabled(next(model.parameters()).device.type)
                                   else "fused_recurrent_gated_delta_rule")
                                   if model.config.get("backend") == "fla" else
                                   "mamba_chunk_scan_combined" if model.config.get("backend")
                                   == "mamba_ssm" else None) if native_used else None,
                               "one_frame_scan": "pytorch_reference_one_frame_recurrence"
                                   if model.family in {"mamba2", "gated_delta"} else "pytorch",
                               "triton_fp32_dot_precision": "ieee" if model.config.get("backend")
                                   in {"mamba_ssm", "fla"} and native_used else None,
                               "deployment_timing": False},
        "sample_fps": manifest["sample_fps"],
        "feature_contract_hash": contract_hash,
        "split_hash": fingerprint(manifest["split_definition"]),
        "label_schema": schema,
        "model": model.description(),
        "oracle_occlusion_reset_seconds": oracle_occlusion_reset_seconds,
        "provenance": provenance(),
        "sequences": [prediction_rows[row["sequence_id"]] for row in selected]
        if output is not None else [],
        "training_frame_counts": checkpoint.get("training_frame_counts") if checkpoint else None,
    }
    if checkpoint:
        report["training_config"] = checkpoint["config"]["training"]
        report["training_provenance"] = checkpoint["provenance"]
        report["selected_epoch"] = checkpoint["epoch"]
    if output is not None:
        write_json(output / "evaluation.json", report)
    return report
