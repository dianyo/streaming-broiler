from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from poultry.common import (
    IGNORE,
    digest,
    fingerprint,
    provenance,
    read_json,
    seed_all,
    tree_map,
    write_json,
)
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.evaluation.inference import evaluate_model
from poultry.models.temporal import build_model
from poultry.observability import TrainingObserver


def loss_sum(logits, targets, weights=None, focal_gamma=0):
    valid = targets != IGNORE
    if not valid.any():
        return logits.sum() * 0
    values = F.cross_entropy(
        logits[valid].float(), targets[valid], weight=weights, reduction="none"
    )
    if focal_gamma:
        probability = (
            F.softmax(logits[valid].float(), -1).gather(1, targets[valid, None]).squeeze(1)
        )
        values = values * (1 - probability).pow(focal_gamma)
    return values.sum()


def sequence_batches(rows, batch_size, seed):
    """Visit every complete track once; group similar lengths to limit padding."""
    rng = random.Random(seed)
    if batch_size == 1:
        order = list(rows)
        rng.shuffle(order)
        return [[row] for row in order]
    order = sorted(rows, key=lambda row: (row["num_frames"], row["sequence_id"]))
    batches = []
    bucket_size = batch_size * 8
    for start in range(0, len(order), bucket_size):
        bucket = order[start:start + bucket_size]
        rng.shuffle(bucket)
        batches.extend(bucket[index:index + batch_size]
                       for index in range(0, len(bucket), batch_size))
    rng.shuffle(batches)
    return batches


def loss_per_sequence(logits, targets, weights=None, focal_gamma=0):
    """Summed supervised loss for each lane; ignored padding contributes zero."""
    values = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
        weight=weights, ignore_index=IGNORE, reduction="none",
    ).reshape(targets.shape)
    if focal_gamma:
        probability = F.softmax(logits.float(), -1).gather(
            -1, targets.clamp_min(0)[..., None]).squeeze(-1)
        values = values * (1 - probability).pow(focal_gamma)
    return values.sum(dim=1)


def batch_chunk(arrays, start, chunk_steps):
    """Only trailing padding is added; no track is replaced within a batch."""
    lengths = [len(item["labels"]) for item in arrays]
    steps = min(chunk_steps, max(lengths) - start)
    features = np.zeros((len(arrays), steps, arrays[0]["features"].shape[1]), dtype=np.float32)
    labels = np.full((len(arrays), steps), IGNORE, dtype=np.int64)
    postures = np.full_like(labels, IGNORE)
    frames = 0
    for lane, item in enumerate(arrays):
        count = max(0, min(steps, lengths[lane] - start))
        if count:
            features[lane, :count] = item["features"][start:start + count]
            labels[lane, :count] = item["labels"][start:start + count]
            postures[lane, :count] = item["posture_labels"][start:start + count]
            frames += count
    return features, labels, postures, frames


def _validate_resume_header(saved, config, contract_hash, split_hash, manifest, schema, input_dim):
    if (
        saved["feature_contract_hash"] != contract_hash
        or saved["feature_contract"] != manifest["feature_contract"]
        or saved["split_hash"] != split_hash
        or saved["model_config"] != config["model"]
        or saved["config"]["model"] != config["model"]
        or saved["label_schema"] != schema
        or saved["input_dim"] != input_dim
        or saved["dataset_version"] != manifest["dataset_version"]
    ):
        raise ValueError("Resume checkpoint does not match model/features/split/schema")
    spec, previous = config["training"], saved["config"]["training"]
    # An explicit resume may tune the batch size; all other optimizer/data settings
    # still have to match. The change is retained in checkpoint and epoch history.
    for key in (set(spec) | set(previous)) - {"epochs", "patience", "cpu_threads", "batch_size"}:
        if previous.get(key) != spec.get(key):
            raise ValueError(f"Resume training setting changed: {key}")


def _selected_epoch(saved):
    """Validate the durable checkpoint's score/stopping history without evaluating again."""
    history = saved["history"]
    metric = saved["config"]["training"].get("selection_metric", "macro_f1")
    if not history or saved["epoch"] != len(history) - 1:
        raise ValueError("Resume checkpoint epoch/history disagree")
    score, selected = -1.0, None
    for epoch, entry in enumerate(history):
        current = entry["validation"][metric]
        if entry["epoch"] != epoch or not math.isfinite(current):
            raise ValueError("Resume checkpoint has invalid validation history")
        if current > score:
            score, selected = current, epoch
    if (selected is None or saved["best_score"] != score
            or saved["stale_epochs"] != saved["epoch"] - selected):
        raise ValueError("Resume checkpoint best score/stale count disagree with history")
    return selected


def _recover_checkpoint_pair(saved, output, validate_header):
    """Repair the last-before-best interruption window; never invent missing older weights."""
    selected = _selected_epoch(saved)
    best_path = output / "best.pt"
    best = None
    if best_path.is_file():
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        validate_header(best)
        best_selected = _selected_epoch(best)
        if best_selected != best["epoch"] or best["epoch"] > saved["epoch"]:
            raise ValueError("Resume best checkpoint is not the selected epoch or is ahead of last")
        if best["best_score"] > saved["best_score"]:
            raise ValueError("Resume best checkpoint score is ahead of last")
    matches = (best is not None and best["epoch"] == selected
               and best["best_score"] == saved["best_score"])
    recovered = False
    if not matches:
        if saved["stale_epochs"] != 0:
            raise ValueError("Unrecoverable best checkpoint: last contains later, non-selected weights")
        temporary = output / "best.tmp"
        torch.save(saved, temporary)
        temporary.replace(best_path)
        recovered = True
    elif saved["stale_epochs"] == 0:
        left, right = saved["model_state"], best["model_state"]
        if (left.keys() != right.keys() or any(
                left[key].dtype != right[key].dtype or left[key].shape != right[key].shape
                or not torch.equal(left[key], right[key]) for key in left)):
            raise ValueError("Resume best/last model states disagree at the selected epoch")
    # A kill after best.pt replacement can leave the full validation report stale too.
    chosen, source = (saved, "last.pt") if recovered else (best, "best.pt")
    metrics = chosen["history"][-1]["validation"]
    try:
        validation = read_json(output / "best_validation.json")
    except (OSError, ValueError):
        validation = {}
    if not isinstance(validation, dict) or not isinstance(validation.get("metrics", {}), dict):
        validation = {}
    if (validation.get("selected_epoch") != chosen["epoch"]
            or any(validation.get("metrics", {}).get(key) != value for key, value in metrics.items())):
        write_json(output / "best_validation.json", {
            "metrics": metrics, "selected_epoch": chosen["epoch"],
            "recovered_from_checkpoint": True, "recovered_from": source,
            "checkpoint_sha256": digest(output / source),
            "header_sha256": fingerprint({key: chosen[key] for key in (
                "model_config", "config", "input_dim", "label_schema", "feature_contract_hash",
                "split_hash", "feature_contract", "epoch", "best_score", "stale_epochs")}),
            "detail_scope": "checkpoint_history_metrics_only",
        })
    write_json(output / "history.json", saved["history"])
    return recovered


def train(root, output, config, device="cuda", resume=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(f"Select a fresh run output or use --resume: {output}")
    observer = TrainingObserver(output, config, resume)
    try:
        return _train(root, output, config, device, resume, observer)
    except BaseException as error:
        observer.fail(error)
        raise
    finally:
        observer.close()


def _train(root, output, config, device, resume, observer):
    root, output = Path(root), Path(output)
    manifest, schema = load_manifest(root), read_json(root / "label_schema.json")
    contract_hash = verify_feature_contract(root, manifest)
    split_hash = fingerprint(manifest["split_definition"])
    spec = config["training"]
    if spec.get("mode", "stateful") != "stateful":
        raise ValueError("Training mode must be stateful")
    batch_size = spec.get("batch_size", 1)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if spec["epochs"] < 1 or spec["chunk_steps"] < 1:
        raise ValueError("epochs and chunk_steps must be positive")
    output.mkdir(parents=True, exist_ok=True)
    seed_all(spec["seed"])
    if str(device) == "cpu":
        torch.set_num_threads(spec.get("cpu_threads", 1))
    selected = [r for r in manifest["sequences"] if r["split"] == "train"]
    if not selected:
        raise ValueError("No training sequences")
    input_dim = manifest["feature_contract"]["encoder"]["feature_dim"]
    model = build_model(
        config["model"],
        input_dim,
        len(schema["actions"]),
        len(schema["postures"]) if spec.get("posture_weight", 0) else 0,
    ).to(device)
    counts = np.zeros(len(schema["actions"]), dtype=np.int64)
    for row in tqdm(selected, desc=f"{model.family} load train labels", unit="seq",
                    file=sys.stderr, ascii=True, ncols=110, mininterval=2):
        labels = load_sequence(root, row)["labels"]
        counts += np.bincount(labels[labels != IGNORE], minlength=len(counts))
    weight = None
    if spec.get("loss", "ce") == "weighted_ce":
        weights = np.divide(
            counts.sum(),
            len(counts) * counts,
            out=np.zeros(len(counts), dtype=float),
            where=counts > 0,
        )
        weight = torch.tensor(weights, device=device, dtype=torch.float32)
    elif spec.get("loss", "ce") not in {"ce", "focal"}:
        raise ValueError("loss must be ce, weighted_ce or focal")
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or getattr(p, "_no_weight_decay", False) else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0}],
        lr=spec["learning_rate"],
        weight_decay=spec["weight_decay"],
    )
    start_epoch, best, stale, history = 0, -1.0, 0, []
    batch_size_changes = []
    if resume:
        if Path(resume).resolve() != (output / "last.pt").resolve():
            raise ValueError("Resume from last.pt in the original run directory")
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        def validate_header(checkpoint):
            _validate_resume_header(checkpoint, config, contract_hash, split_hash,
                                    manifest, schema, input_dim)
        validate_header(saved)
        batch_size_changes = list(saved.get("batch_size_changes", []))
        previous_batch = saved["config"]["training"].get("batch_size", 1)
        if previous_batch != batch_size:
            batch_size_changes.append({
                "from": previous_batch, "to": batch_size, "starting_epoch": saved["epoch"] + 1,
                "resume_checkpoint_sha256": digest(resume),
            })
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        recovered = _recover_checkpoint_pair(saved, output, validate_header)
        start_epoch, best, stale, history = (
            saved["epoch"] + 1,
            saved["best_score"],
            saved["stale_epochs"],
            saved["history"],
        )
    amp = spec.get("amp", False)
    if amp and torch.device(device).type != "cuda":
        raise ValueError("AMP is configured only for CUDA; disable it for CPU smoke tests")
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured bf16 AMP is unsupported; set training.amp=false")
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    write_json(
        output / "run.json",
        {
            **provenance(config),
            "dataset_manifest_sha256": digest(root / "manifest.json"),
            "dataset_version": manifest["dataset_version"],
            "data_config": manifest["data_config"],
            "feature_contract_hash": contract_hash,
            "split_hash": split_hash,
            "model": model.description(),
            "training_frame_counts": counts.tolist(),
            "batch_size": batch_size,
            "batch_size_changes": batch_size_changes,
            "batching": "Complete tracks with trailing masked padding; equal per-track objective; state detached by chunk",
        },
    )
    observer.initialize(
        config, start_epoch=start_epoch, device=str(device),
        sequences_per_epoch=len(selected), chunk_steps=spec["chunk_steps"],
        best_validation_score=best, loss_kind=spec.get("loss", "ce"),
        chunks_completed=sum(entry.get("train_chunks", 0) for entry in history),
        batch_size=batch_size,
    )
    if resume and recovered:
        observer.event("best_checkpoint_recovered", recovered_from="last.pt",
                       selected_epoch=saved["epoch"])
    if resume and previous_batch != batch_size:
        observer.event("batch_size_changed", previous_batch_size=previous_batch,
                       batch_size=batch_size, starting_epoch=start_epoch + 1)
    stop_reason = "epochs_completed"
    already_stopped = (
        bool(resume) and spec.get("patience", 0) and stale >= spec["patience"]
        and saved["config"]["training"].get("patience", 0) == spec["patience"]
    )
    if already_stopped:
        stop_reason = "early_stopping"
    for epoch in range(start_epoch, start_epoch if already_stopped else spec["epochs"]):
        train_started = time.perf_counter()
        observer.event("epoch_started", phase="training", epoch=epoch + 1,
                       sequence_index=0, chunk_index=0)
        seed_all(spec["seed"] + epoch)
        batches = sequence_batches(selected, batch_size, spec["seed"] + epoch)
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        warmup = spec.get("warmup_epochs", 0)
        factor = min(1.0, (epoch + 1) / warmup) if warmup else 1.0
        for group in optimizer.param_groups:
            group["lr"] = spec["learning_rate"] * factor
        observer.progress(learning_rate=optimizer.param_groups[0]["lr"])
        model.train()
        running_loss, running_ce, supervised, frames = 0.0, 0.0, 0, 0
        gradient_norms = []
        chunks, padding_frames, sequences_completed = 0, 0, 0
        total_chunks = sum((max(row["num_frames"] for row in rows) + spec["chunk_steps"] - 1)
                           // spec["chunk_steps"] for rows in batches)
        with tqdm(total=total_chunks, desc=f"{model.family} Epoch {epoch + 1}/{spec['epochs']} train",
                  unit="chunk", file=sys.stderr, ascii=True, ncols=110,
                  mininterval=2) as train_progress:
            for batch_index, rows in enumerate(batches, 1):
                members = [load_sequence(root, row, features=True) for row in rows]
                action_counts = [int((item["labels"] != IGNORE).sum()) for item in members]
                posture_counts = [int((item["posture_labels"] != IGNORE).sum()) for item in members]
                single = len(members) == 1
                if single:
                    arrays = members[0]
                    n_action, n_posture = action_counts[0], posture_counts[0]
                else:
                    denominators = torch.tensor(action_counts, device=device, dtype=torch.float32).clamp_min(1)
                    posture_denominators = torch.tensor(posture_counts, device=device, dtype=torch.float32).clamp_min(1)
                state = None
                optimizer.zero_grad(set_to_none=True)
                sequence_frames = max(len(item["labels"]) for item in members)
                observer.progress(
                    sequence_index=sequences_completed + len(rows),
                    sequence_id=rows[0]["sequence_id"] if single else None,
                    sequence_ids=[row["sequence_id"] for row in rows],
                    batch_index=batch_index, batches_per_epoch=len(batches),
                    batch_size=batch_size, active_batch_sequences=len(rows),
                    sequence_frames=sequence_frames, chunk_index=0,
                    chunks_in_sequence=(sequence_frames + spec["chunk_steps"] - 1)
                    // spec["chunk_steps"],
                )
                for chunk_index, start in enumerate(
                    range(0, sequence_frames, spec["chunk_steps"]), 1
                ):
                    end = start + spec["chunk_steps"]
                    if single:
                        x = torch.tensor(np.array(arrays["features"][start:end], copy=True), device=device)[None]
                        y = torch.tensor(arrays["labels"][start:end], device=device)
                        count = len(arrays["labels"][start:end])
                    else:
                        batch_x, batch_y, batch_postures, count = batch_chunk(members, start, spec["chunk_steps"])
                        x = torch.tensor(batch_x, device=device)
                        y = torch.tensor(batch_y, device=device)
                        padding_frames += y.numel() - count
                    with torch.autocast(
                        device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp
                    ):
                        result, state = model(x, state, return_state=True)
                        gamma = spec.get("focal_gamma", 2) if spec.get("loss") == "focal" else 0
                        if single:
                            action_loss = loss_sum(result["actions"][0], y, weight, gamma)
                            loss = action_loss / max(1, n_action)
                            if model.posture_head is not None and n_posture:
                                posture = torch.tensor(arrays["posture_labels"][start:end], device=device)
                                loss = loss + spec["posture_weight"] * loss_sum(result["postures"][0], posture) / n_posture
                        else:
                            per_track = loss_per_sequence(result["actions"], y, weight, gamma)
                            action_loss = per_track.sum()
                            loss = (per_track / denominators).mean()
                            if model.posture_head is not None:
                                posture = torch.tensor(batch_postures, device=device)
                                loss = loss + spec["posture_weight"] * (
                                    loss_per_sequence(result["postures"], posture) / posture_denominators
                                ).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Nonfinite loss at epoch {epoch}, batch {batch_index}"
                        )
                    loss.backward()
                    running_loss += float(action_loss.detach())
                    # Keep the historical objective unchanged, and report plain supervised CE
                    # separately when focal/class weighting changes that objective.
                    if weight is not None or spec.get("loss") == "focal":
                        with torch.no_grad():
                            running_ce += float(
                                loss_sum(result["actions"][0].detach(), y) if single else
                                loss_per_sequence(result["actions"].detach(), y).sum())
                    else:
                        running_ce = running_loss
                    supervised += int((y != IGNORE).sum())
                    state = tree_map(lambda tensor: tensor.detach(), state)
                    frames += count
                    chunks += 1
                    train_progress.set_postfix(batch=f"{batch_index}/{len(batches)}",
                                               bs=len(rows), CE=f"{running_ce / max(1, supervised):.4f}",
                                               refresh=False)
                    train_progress.update(1)
                    observer.progress(
                        chunk_index=chunk_index, sequence_frames_processed=min(end, sequence_frames),
                        session_chunks_completed=observer.state["session_chunks_completed"] + 1,
                        chunks_completed=observer.state["chunks_completed"] + 1,
                        session_frames_processed=observer.state["session_frames_processed"] + count,
                        train_ce_per_frame=running_ce / max(1, supervised),
                        supervised_frames=supervised,
                    )
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), spec.get("grad_clip", 1.0), error_if_nonfinite=True
                )
                gradient_norms.append(float(gradient_norm))
                # Update after all complete tracks in this batch: weights stay fixed
                # throughout every track, including its detached carried-state chunks.
                optimizer.step()
                sequences_completed += len(rows)
                observer.progress(
                    gradient_norm=float(gradient_norm),
                    training_peak_gpu_bytes=torch.cuda.max_memory_allocated(device)
                    if torch.device(device).type == "cuda" else None,
                )
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - train_started
        observer.event("validation_started", phase="validation", train_seconds=train_seconds)
        validation_started = time.perf_counter()
        val = evaluate_model(model, root, "val", chunk_size=spec.get("validation_chunk_size"))
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        validation_seconds = time.perf_counter() - validation_started
        score = val["metrics"][spec.get("selection_metric", "macro_f1")]
        improved = score > best
        if improved:
            best, stale = score, 0
        else:
            stale += 1
        entry = {
            "epoch": epoch,
            "batch_size": batch_size,
            "optimizer_updates": len(batches),
            "train_sequences": sequences_completed,
            "train_padding_frames": padding_frames,
            "train_ce_per_frame": running_loss / max(1, supervised),
            "validation": {
                k: val["metrics"][k]
                for k in (
                    "macro_f1",
                    "accuracy",
                    "edit",
                    "segment_f1_10",
                    "segment_f1_25",
                    "segment_f1_50",
                )
            },
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_supervised_loss_per_frame": running_loss / max(1, supervised),
            "supervised_ce_per_frame": running_ce / max(1, supervised),
            "gradient_norm": sum(gradient_norms) / max(1, len(gradient_norms)),
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "validation_frames_per_second": sum(
                row["num_frames"] for row in manifest["sequences"] if row["split"] == "val"
            ) / max(validation_seconds, 1e-9),
            "elapsed_seconds": observer.previous_elapsed + time.perf_counter() - observer.started,
            "validation_accuracy_execution": val.get("accuracy_execution"),
            "train_frames_per_second": frames / max(train_seconds, 1e-9),
            "train_frames": frames,
            "train_chunks": chunks,
            "supervised_frames": supervised,
            "training_peak_gpu_bytes": torch.cuda.max_memory_allocated(device)
            if torch.device(device).type == "cuda" else None,
            "training_peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if torch.device(device).type == "cuda" else None,
            "gpu_free_bytes": torch.cuda.mem_get_info(device)[0]
            if torch.device(device).type == "cuda" else None,
        }
        history.append(entry)
        checkpoint = {
            "format_version": 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_config": config["model"],
            "config": config,
            "input_dim": input_dim,
            "label_schema": schema,
            "feature_contract_hash": contract_hash,
            "split_hash": split_hash,
            "feature_contract": manifest["feature_contract"],
            "dataset_version": manifest["dataset_version"],
            "training_frame_counts": counts.tolist(),
            "epoch": epoch,
            "best_score": best,
            "stale_epochs": stale,
            "history": history,
            "batch_size_changes": batch_size_changes,
            "provenance": provenance(config),
        }
        temporary = output / "checkpoint.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "last.pt")
        if improved:
            best_temporary = output / "best.tmp"
            torch.save(checkpoint, best_temporary)
            best_temporary.replace(output / "best.pt")
            write_json(output / "best_validation.json", {**val, "selected_epoch": epoch})
        write_json(output / "history.json", history)
        observer.epoch(
            entry, phase="checkpointed", epochs_completed=epoch + 1,
            best_validation_score=best, stale_epochs=stale,
        )
        print(
            f"Epoch {epoch + 1}: CE={entry['train_ce_per_frame']:.4f}, val macro-F1={score:.2f}",
            flush=True,
        )
        if spec.get("patience", 0) and stale >= spec["patience"]:
            stop_reason = "early_stopping"
            break
    write_json(
        output / "training_summary.json",
        {
            "best_validation_score": best,
            "epochs_completed": len(history),
            "training_peak_gpu_bytes": torch.cuda.max_memory_allocated(device)
            if torch.device(device).type == "cuda"
            else None,
            "model": model.description(),
            "selection_uses": "validation only; test remains untouched",
            "stop_reason": stop_reason,
            "train_seconds": sum(entry.get("train_seconds", 0) for entry in history),
            "validation_seconds": sum(entry.get("validation_seconds", 0) for entry in history),
        },
    )
    observer.finish(epochs_completed=len(history), best_validation_score=best,
                    stop_reason=stop_reason)
    return output / "best.pt"
