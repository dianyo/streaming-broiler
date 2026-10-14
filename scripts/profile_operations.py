#!/usr/bin/env python3
"""Count covered temporal-head arithmetic on CPU; this is not a hardware or speed profile."""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn

from poultry.common import digest, fingerprint, provenance, read_json, write_json
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.deployment.streaming import StreamingPredictor
from poultry.evaluation.inference import load_checkpoint

FAMILIES = ("frame", "tcn", "transformer", "mamba2", "gated_delta")
MATMUL = {"aten::mm", "aten::addmm", "aten::bmm"}
NATIVE_CONV = {"aten::conv1d", "aten::conv2d", "aten::conv3d", "aten::convolution", "aten::_convolution",
               "aten::mkldnn_convolution", "aten::_slow_conv2d_forward"}
COVERAGE = (
    "Partial CPU operator-count estimate, not total model/hardware FLOPs or CPU speed. "
    "Profiler-supported mm/addmm/bmm and native convolution estimates count multiplication and addition "
    "as one operation each (multiply-accumulate=2). Conv1d output geometry supplements only arithmetic "
    "not already counted within the same scoped call. Bias adds, normalization, nonlinear functions, "
    "softmax, rotary arithmetic, elementwise recurrent updates/decay, masking, allocation and memory I/O "
    "are omitted. CPU mathematical SDPA exposes QK/AV matmuls; GPU fused-kernel execution can differ."
)


def _is_descendant(event, ancestor):
    parent = event.cpu_parent
    while parent is not None:
        if parent is ancestor:
            return True
        parent = parent.cpu_parent
    return False


def merge_conv_counts(profiler_flops, conv_calls):
    """Supplement partial Conv1d coverage; never add a second complete convolution count."""
    added = sum(max(0, int(c["mathematical_flops"]) - int(c["profiler_covered_flops"])) for c in conv_calls)
    return {"profiler_supported_flops": int(profiler_flops), "conv1d_added_flops": added,
            "partial_flops_per_invocation": int(profiler_flops) + added}


def count_supported(model, invoke):
    """Profile one invocation with per-Conv1d scopes and no wall-time measurements."""
    handles, calls, contexts = [], [], []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Conv1d):
            continue
        stack = []

        def before(conv, inputs, *, module_name=name, stack=stack):
            tag = f"operation_count_conv1d/{module_name}/{len(calls)}"
            record = {"module": module_name, "scope": tag, "kernel_size": list(conv.kernel_size),
                      "input_channels": conv.in_channels, "output_channels": conv.out_channels,
                      "groups": conv.groups, "mathematical_flops": 0}
            context = torch.profiler.record_function(tag)
            context.__enter__()
            contexts.append(context)
            stack.append((record, context))
            calls.append(record)

        def after(conv, inputs, output, *, stack=stack):
            record, context = stack.pop()
            if torch.is_tensor(output):
                record["output_elements"] = output.numel()
                record["mathematical_flops"] = int(2 * output.numel() * conv.kernel_size[0]
                                                    * (conv.in_channels // conv.groups))
            context.__exit__(None, None, None)
            contexts.remove(context)

        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after, always_call=True))
    try:
        with torch.inference_mode(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True, with_flops=True
        ) as profile:
            invoke()
    finally:
        for handle in handles:
            handle.remove()
        for context in reversed(contexts):
            context.__exit__(None, None, None)
    events = list(profile.events())
    positive = [e for e in events if e.name in MATMUL | NATIVE_CONV and (e.flops or 0) > 0]
    # A native convolution may delegate to a countable matmul. Keep its leaf arithmetic only.
    counted = [e for e in positive if not any(_is_descendant(child, e) for child in positive if child is not e)]
    operators = defaultdict(lambda: {"calls": 0, "flops": 0})
    for event in counted:
        operators[event.name]["calls"] += 1
        operators[event.name]["flops"] += int(event.flops)
    scope_events = {e.name: e for e in events if e.name.startswith("operation_count_conv1d/")}
    for call in calls:
        scope = scope_events[call["scope"]]
        call["profiler_covered_flops"] = sum(int(e.flops) for e in counted if _is_descendant(e, scope))
        call["added_flops"] = max(0, call["mathematical_flops"] - call["profiler_covered_flops"])
    result = merge_conv_counts(sum(e["flops"] for e in operators.values()), calls)
    result.update(covered_operators=dict(operators), conv1d_calls=calls,
                  zero_or_omitted_operator_names=sorted({e.name for e in events
                      if e.name.startswith("aten::") and e.name not in MATMUL | NATIVE_CONV}),
                  coverage_note=COVERAGE)
    return result


def validate_training_receipt(plan, task, receipt, expected_source):
    """Independently verify current source and checkpoint inputs before profiling."""
    if plan["contract"]["source"] != expected_source:
        raise ValueError("Frozen source changed before operation counting")
    if (receipt.get("contract_hash") != plan["contract_hash"]
            or receipt.get("task_hash") != fingerprint(task)):
        raise ValueError("Malformed or mismatched training completion receipt")
    checkpoint = str(Path(task["output"]) / "best.pt")
    expected = receipt.get("artifacts", {}).get(checkpoint)
    if expected is None or digest(checkpoint) != expected:
        raise ValueError("Checkpoint checksum differs from verified training receipt")
    return checkpoint


def collect_inputs(root):
    from poultry.experiments import _validate_contract, source_contract, verified_tasks
    root = Path(root).resolve()
    plan = read_json(root / "research_manifest.json")
    _validate_contract(plan, verify_content=True)
    receipts = verified_tasks(plan, root)
    current_source = source_contract(plan["contract"]["project"])
    tasks = {t["id"]: t for t in plan["tasks"]}
    checkpoints = {}
    for family in FAMILIES:
        identifier = f"main/{family}/seed0/train"
        if identifier not in tasks or identifier not in receipts:
            raise ValueError(f"Missing verified main seed-0 training checkpoint: {family}")
        checkpoints[family] = validate_training_receipt(plan, tasks[identifier], receipts[identifier], current_source)
    features = Path(plan["contract"]["features"])
    manifest = load_manifest(features)
    if verify_feature_contract(features, manifest) != plan["contract"]["feature_contract_hash"]:
        raise ValueError("Operation-count feature contract mismatch")
    row = manifest["sequences"][0]  # Identical deterministic pool chosen by poultry benchmark CLI.
    if digest(features / row["feature_file"]) != row["feature_sha256"]:
        raise ValueError("Corrupt real-feature pool")
    pool = torch.as_tensor(np.array(load_sequence(features, row, features=True)["features"], copy=True),
                           dtype=torch.float32)
    return plan, checkpoints, pool, row


def atomic_csv(path, rows):
    path = Path(path)
    fields = ["family", "parameters", "history_before_current", "protocol", "state_bytes_before",
              "state_bytes", "profiler_supported_flops", "conv1d_added_flops",
              "partial_flops_per_observation", "scope", "coverage_note"]
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        temporary = handle.name
    os.replace(temporary, path)


def profile_operations(root, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh operation-count output directory")
    plan, checkpoints, pool, row = collect_inputs(root)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    rows = []
    try:
        for family in FAMILIES:
            conditions = [(100, {"mode": "stream"}), (1000, {"mode": "stream"})]
            if family == "transformer":
                conditions.append((1000, {"mode": "stream", "transformer_full_history": True}))
            for history, protocol in conditions:
                model, checkpoint = load_checkpoint(checkpoints[family], "cpu", "reference")
                if checkpoint["feature_contract_hash"] != plan["contract"]["feature_contract_hash"]:
                    raise ValueError("Checkpoint and feature-pool contracts differ")
                model.eval()
                engine = StreamingPredictor(model, checkpoint["feature_contract"]["sample_fps"], protocol)
                # Math SDPA preserves the causal model while exposing countable QK and AV matmuls.
                if family == "transformer":
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    context = sdpa_kernel(SDPBackend.MATH)
                else:
                    context = nullcontext()
                with context:
                    for i in range(history):
                        engine.update("operations", pool[i % len(pool)], i / engine.sample_fps)
                    before = engine.memory_bytes()
                    counts = count_supported(model, lambda: engine.update(
                        "operations", pool[history % len(pool)], history / engine.sample_fps))
                rows.append({"family": family, "parameters": model.description()["parameters"],
                    "history_before_current": history, "protocol": json.dumps(protocol, sort_keys=True),
                    "protocol_config": protocol, "state_bytes_before": before,
                    "state_bytes": engine.memory_bytes(), **counts,
                    "partial_flops_per_observation": counts["partial_flops_per_invocation"],
                    "scope": "partial CPU arithmetic count for one portable current-frame update",
                    "cpu_threads": 1, "dtype": "float32", "sdpa_backend": "math" if family == "transformer" else None,
                    "checkpoint": checkpoints[family], "checkpoint_sha256": digest(checkpoints[family])})
    finally:
        torch.set_num_threads(old_threads)
    output.mkdir(parents=True)
    payload = {"format_version": 1, "research_contract_hash": plan["contract_hash"],
        "feature_contract_hash": plan["contract"]["feature_contract_hash"],
        "selection": "All main seed-0 families; history 100/1000; Transformer full-history additionally1000; no quality selection",
        "feature_pool_repetition": "Real first-sequence features repeat cyclically, exactly as the timing benchmark pool; no accuracy is inferred",
        "feature_pool_sequence_id": row["sequence_id"], "feature_pool_sha256": row["feature_sha256"],
        "rows": rows, "coverage_note": COVERAGE, "cpu_speed_not_measured": True,
        "hardware_flops_not_measured": True, "provenance": provenance()}
    write_json(output / "operation_counts.json", payload)
    atomic_csv(output / "operation_counts.csv", rows)
    write_json(output / "operations_manifest.json", {
        "research_contract_hash": plan["contract_hash"],
        "feature_contract_hash": plan["contract"]["feature_contract_hash"], "rows": len(rows),
        "generator_sha256": digest(__file__), "coverage_note": COVERAGE,
        "files_sha256": {name: digest(output / name) for name in ("operation_counts.json", "operation_counts.csv")},
        "source_files_sha256": {
            str(Path(root).resolve() / "research_manifest.json"): digest(Path(root) / "research_manifest.json"),
            **({str(Path(plan["contract"]["features"]) / "manifest.json"):
                digest(Path(plan["contract"]["features"]) / "manifest.json")}
                if "features" in plan["contract"] else {}),
            **{str(p): digest(p) for p in checkpoints.values()},
            **{str(Path(root).resolve() / "receipts" / f"main/{f}/seed0/train.json"):
                digest(Path(root) / "receipts" / f"main/{f}/seed0/train.json") for f in FAMILIES},
        }})
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = profile_operations(args.root, args.output)
    print({"operation_count_rows": len(result["rows"]), "scope": "partial CPU arithmetic only",
           "manifest": str(Path(args.output).resolve() / "operations_manifest.json")})


if __name__ == "__main__":
    main()
