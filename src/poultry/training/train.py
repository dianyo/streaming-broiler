from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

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


def train(root, output, config, device="cuda", resume=None):
    root, output = Path(root), Path(output)
    manifest, schema = load_manifest(root), read_json(root / "label_schema.json")
    contract_hash = verify_feature_contract(root, manifest)
    split_hash = fingerprint(manifest["split_definition"])
    spec = config["training"]
    if spec.get("mode", "stateful") != "stateful" or spec.get("batch_size", 1) != 1:
        raise ValueError(
            "Stateful sequence training currently uses batch_size=1; no silent switch to independent windows"
        )
    if spec["epochs"] < 1 or spec["chunk_steps"] < 1:
        raise ValueError("epochs and chunk_steps must be positive")
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError(f"Select a fresh run output or use --resume: {output}")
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
    for row in selected:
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
    if resume:
        if Path(resume).resolve().parent != output.resolve() or not (output / "best.pt").is_file():
            raise ValueError("Resume in the original run directory, which must contain best.pt")
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if (
            saved["feature_contract_hash"] != contract_hash
            or saved["split_hash"] != split_hash
            or saved["model_config"] != config["model"]
        ):
            raise ValueError("Resume checkpoint does not match model/features/split")
        for key in set(spec) - {"epochs", "patience", "cpu_threads"}:
            if saved["config"]["training"].get(key) != spec[key]:
                raise ValueError(f"Resume training setting changed: {key}")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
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
        },
    )
    for epoch in range(start_epoch, spec["epochs"]):
        seed_all(spec["seed"] + epoch)
        order = list(selected)
        random.Random(spec["seed"] + epoch).shuffle(order)
        warmup = spec.get("warmup_epochs", 0)
        factor = min(1.0, (epoch + 1) / warmup) if warmup else 1.0
        for group in optimizer.param_groups:
            group["lr"] = spec["learning_rate"] * factor
        model.train()
        running_loss, supervised = 0.0, 0
        for row in order:
            arrays = load_sequence(root, row, features=True)
            n_action = int((arrays["labels"] != IGNORE).sum())
            n_posture = int((arrays["posture_labels"] != IGNORE).sum())
            state = None
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(arrays["labels"]), spec["chunk_steps"]):
                end = start + spec["chunk_steps"]
                x = torch.tensor(np.array(arrays["features"][start:end], copy=True), device=device)[
                    None
                ]
                y = torch.tensor(arrays["labels"][start:end], device=device)
                with torch.autocast(
                    device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp
                ):
                    result, state = model(x, state, return_state=True)
                    action_loss = loss_sum(
                        result["actions"][0],
                        y,
                        weight,
                        spec.get("focal_gamma", 2) if spec.get("loss") == "focal" else 0,
                    )
                    loss = action_loss / max(1, n_action)
                    if model.posture_head is not None and n_posture:
                        posture = torch.tensor(arrays["posture_labels"][start:end], device=device)
                        loss = (
                            loss
                            + spec["posture_weight"]
                            * loss_sum(result["postures"][0], posture)
                            / n_posture
                        )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Nonfinite loss at epoch {epoch}, {row['sequence_id']}"
                    )
                loss.backward()
                running_loss += float(action_loss.detach())
                supervised += int((y != IGNORE).sum())
                state = tree_map(lambda tensor: tensor.detach(), state)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), spec.get("grad_clip", 1.0), error_if_nonfinite=True
            )
            # Update only after the full sequence, avoiding stale caches within a track.
            optimizer.step()
        val = evaluate_model(model, root, "val")
        score = val["metrics"][spec.get("selection_metric", "macro_f1")]
        improved = score > best
        if improved:
            best, stale = score, 0
        else:
            stale += 1
        entry = {
            "epoch": epoch,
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
            "provenance": provenance(config),
        }
        temporary = output / "checkpoint.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "last.pt")
        if improved:
            torch.save(checkpoint, output / "best.pt")
            write_json(output / "best_validation.json", val)
        write_json(output / "history.json", history)
        print(
            f"Epoch {epoch + 1}: CE={entry['train_ce_per_frame']:.4f}, val macro-F1={score:.2f}",
            flush=True,
        )
        if spec.get("patience", 0) and stale >= spec["patience"]:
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
        },
    )
    return output / "best.pt"
