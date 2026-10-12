from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from poultry.common import fingerprint, provenance, read_json, write_json
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.data.labels import out_of_sight_ids
from poultry.deployment.streaming import StreamingPredictor
from poultry.evaluation.metrics import TASMetrics
from poultry.models.temporal import build_model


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
def predict_sequence(
    model,
    arrays,
    fps,
    protocol=None,
    track="sequence",
    oracle_occlusion_reset_seconds=None,
    out_of_sight_id=None,
):
    device = next(model.parameters()).device
    engine = StreamingPredictor(model, fps, protocol)
    output = {"actions": []}
    if model.posture_head is not None:
        output["postures"] = []
    occlusion_start = None
    occlusion_ids = (
        set(out_of_sight_id or [])
        if isinstance(out_of_sight_id, (list, tuple))
        else ({out_of_sight_id} if out_of_sight_id is not None else set())
    )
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
):
    root = Path(root)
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
    prediction_rows = []
    for row in selected:
        arrays = load_sequence(root, row, features=True)
        probabilities = predict_sequence(
            model,
            arrays,
            manifest["sample_fps"],
            protocol,
            row["sequence_id"],
            oracle_occlusion_reset_seconds,
            out_of_sight_ids(schema),
        )
        predicted = probabilities["actions"].argmax(-1)
        metrics.update(predicted, arrays["labels"], row["sequence_id"])
        if posture_metrics is not None:
            posture_metrics.update(
                probabilities["postures"].argmax(-1), arrays["posture_labels"], row["sequence_id"]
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
            prediction_rows.append({**row, "prediction_file": relative})
    report = {
        "metrics": metrics.compute(),
        "posture_metrics": posture_metrics.compute() if posture_metrics else None,
        "split": split,
        "dataset_version": manifest["dataset_version"],
        "protocol": protocol or {"mode": "stream"},
        "sample_fps": manifest["sample_fps"],
        "feature_contract_hash": contract_hash,
        "split_hash": fingerprint(manifest["split_definition"]),
        "label_schema": schema,
        "model": model.description(),
        "oracle_occlusion_reset_seconds": oracle_occlusion_reset_seconds,
        "provenance": provenance(),
        "sequences": prediction_rows,
        "training_frame_counts": checkpoint.get("training_frame_counts") if checkpoint else None,
    }
    if checkpoint:
        report["training_config"] = checkpoint["config"]["training"]
        report["training_provenance"] = checkpoint["provenance"]
        report["selected_epoch"] = checkpoint["epoch"]
    if output is not None:
        write_json(output / "evaluation.json", report)
    return report
