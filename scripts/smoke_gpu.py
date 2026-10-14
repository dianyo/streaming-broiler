#!/usr/bin/env python3
"""Bounded synthetic CUDA diagnostics; no dataset, weights or optional kernels required.

Run from the repository root: python scripts/smoke_gpu.py --output artifacts/smoke_gpu
These generated-feature results are correctness fixtures, never research results.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from poultry.common import load_config, provenance, seed_all, state_bytes, tree_map, write_json
from poultry.data.store import load_manifest, load_sequence
from poultry.data.synthetic import synthetic_cache
from poultry.deployment.benchmark import benchmark
from poultry.evaluation.inference import evaluate_model, load_checkpoint
from poultry.models.temporal import build_model
from poultry.training.train import train


FAMILIES = ("frame", "tcn", "transformer", "mamba2", "gated_delta")
TOLERANCES = {"fp32": {"atol": 3e-5, "rtol": 3e-5}, "bf16": {"atol": 0.06, "rtol": 0.06}}


def model_config(family):
    return {
        "family": family,
        "hidden_dim": 16,
        "layers": 2 if family != "frame" else 0,
        "kernel_size": 3,
        "heads": 2,
        "head_dim": 8,
        "state_dim": 4,
        "conv_size": 3,
        "dropout": 0,
        "max_context": 8,
        "backend": "reference",
    }


def check_finite_state(state):
    def check(tensor):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError("Nonfinite retained temporal state")
        return tensor

    tree_map(check, state)


@torch.no_grad()
def paths(model, x, amp):
    """Compare whole, carried chunks and individual steps beyond the cache limit."""
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        whole, final = model(x, return_state=True)
        chunks, state = [], None
        for start in range(0, x.shape[1], 11):
            result, state = model(x[:, start : start + 11], state, return_state=True)
            chunks.append(result["actions"])
        chunked = torch.cat(chunks, dim=1)
        steps, step_state = [], None
        for t in range(x.shape[1]):
            result, step_state = model.step(x[:, t], step_state)
            steps.append(result["actions"])
        stepped = torch.stack(steps, dim=1)
    tolerance = TOLERANCES["bf16" if amp else "fp32"]
    torch.testing.assert_close(whole["actions"], chunked, **tolerance)
    torch.testing.assert_close(whole["actions"], stepped, **tolerance)
    torch.testing.assert_close(final, state, **tolerance)
    torch.testing.assert_close(final, step_state, **tolerance)
    for retained in (final, state, step_state):
        check_finite_state(retained)
    # Changing future observations must not change earlier predictions.
    changed = x.clone()
    changed[:, 17:] = torch.randn_like(changed[:, 17:]) * 10
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        altered = model(changed)["actions"]
    torch.testing.assert_close(whole["actions"][:, :17], altered[:, :17], **tolerance)
    return whole["actions"].float(), stepped.float(), {
        "chunk_max_abs_error": float((whole["actions"].float() - chunked.float()).abs().max()),
        "step_max_abs_error": float((whole["actions"].float() - stepped.float()).abs().max()),
        "state_bytes": state_bytes(final),
        "causality_passed": True,
    }


def gradient_check(model, x, amp):
    model.train()
    model.zero_grad(set_to_none=True)
    features = x.detach().clone().requires_grad_(True)
    targets = torch.arange(x.shape[1], device=x.device)[None].expand(x.shape[0], -1) % 3
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(features)["actions"]
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 3), targets.reshape(-1))
    loss.backward()
    if not torch.isfinite(loss) or not torch.isfinite(features.grad).all():
        raise FloatingPointError("Nonfinite loss or input gradient")
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError("Missing or nonfinite parameter gradient")
    norm = sum(float(g.float().square().sum()) for g in gradients) ** 0.5
    if norm == 0:
        raise AssertionError("All parameter gradients are zero")
    model.zero_grad(set_to_none=True)
    return {"loss": float(loss.detach()), "gradient_norm": norm, "passed": True}


@torch.no_grad()
def check_trained_precision(model, features):
    """A bf16-trained checkpoint must support fresh-state fp32 streaming inference."""
    model.eval()
    x = torch.as_tensor(np.array(features, copy=True), device="cuda", dtype=torch.float32)[None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        bf16 = model(x)["actions"].float()
    state, outputs = None, []
    for t in range(x.shape[1]):
        result, state = model.step(x[:, t], state)
        outputs.append(result["actions"])
    fp32 = torch.stack(outputs, dim=1)
    torch.testing.assert_close(bf16, fp32, **TOLERANCES["bf16"])
    check_finite_state(state)
    return {
        "max_abs_logit_error": float((bf16 - fp32).abs().max()),
        "argmax_agreement_fraction": float((bf16.argmax(-1) == fp32.argmax(-1)).float().mean()),
        "passed": True,
    }


def run(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Select a fresh smoke destination: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; this diagnostic never falls back to CPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This diagnostic requires CUDA bf16 support")
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(0)
    summary = {
        "purpose": "Synthetic CUDA correctness diagnostic; not publishable research results",
        "data_warning": "Generated labels/features; no real encoder or Big Broiler data",
        "backend": "portable PyTorch reference; optional training kernels are not tested",
        "provenance": provenance(),
        "tolerances": TOLERANCES,
        "bounds": {
            "families": 5,
            "parity_steps": 33,
            "epochs_per_family": 2,
            "benchmark_lengths": [10, 50],
        },
        "status": "running",
        "families": {},
    }
    write_json(output / "SMOKE_ONLY.json", summary)
    started = time.perf_counter()
    try:
        cache = synthetic_cache(output)
        manifest = load_manifest(cache)
        val_row = next(row for row in manifest["sequences"] if row["split"] == "val")
        val_features = load_sequence(cache, val_row, features=True)["features"]
        for family in FAMILIES:
            print(f"CUDA smoke: {family}", flush=True)
            seed_all(0)
            model = build_model(model_config(family), 8, 3).cuda()
            x = torch.randn(2, 33, 8, device="cuda")
            _, fp32_steps, fp32_report = paths(model, x, False)
            bf16_whole, _, bf16_report = paths(model, x, True)
            torch.testing.assert_close(bf16_whole, fp32_steps, **TOLERANCES["bf16"])
            gradients = {
                "fp32": gradient_check(model, x, False),
                "bf16": gradient_check(model, x, True),
            }
            del model, x
            config = load_config("configs/base.json")
            config["model"] = model_config(family)
            config["training"].update(
                epochs=2,
                patience=0,
                warmup_epochs=0,
                chunk_steps=8,
                learning_rate=0.01,
                posture_weight=0,
                amp=True,
            )
            checkpoint_path = train(cache, output / family / "fit", config, "cuda")
            model, checkpoint = load_checkpoint(checkpoint_path, "cuda")
            precision = check_trained_precision(model, val_features)
            evaluation = evaluate_model(
                model,
                cache,
                "val",
                output=output / family / "validation",
                checkpoint=checkpoint,
            )
            timing = benchmark(
                model,
                8,
                5,
                [10, 50],
                output / family / "benchmark",
                warmup=2,
                feature_pool=val_features,
                hardware_label="cuda-smoke-diagnostic",
            )
            summary["families"][family] = {
                "fp32_parity": fp32_report,
                "bf16_parity": bf16_report,
                "gradients": gradients,
                "bf16_checkpoint_fp32_streaming": precision,
                "validation_metrics": evaluation["metrics"],
                "benchmark": timing["measurements"],
                "training_summary": str(output / family / "fit" / "training_summary.json"),
                "passed": True,
            }
            write_json(output / "SMOKE_ONLY.json", summary)
            del model
        torch.cuda.synchronize()
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "SMOKE_ONLY.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/smoke_gpu")
    result = run(parser.parse_args().output)
    print(f"CUDA smoke {result['status']}: all {len(result['families'])} families", flush=True)
