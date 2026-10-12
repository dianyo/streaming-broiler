from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from poultry.common import provenance, write_json
from poultry.deployment.streaming import StreamingPredictor


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark(
    model,
    input_dim,
    fps,
    lengths,
    output,
    protocol=None,
    warmup=20,
    feature_pool=None,
    hardware_label=None,
):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Benchmark output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if device.type == "cpu":
        torch.set_num_threads(1)
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("Stream lengths must be positive")
    pool = (
        torch.as_tensor(feature_pool, device=device, dtype=torch.float32)
        if feature_pool is not None
        else torch.randn(min(max(lengths), 256), input_dim, device=device)
    )
    engine = StreamingPredictor(model, fps, protocol)
    for t in range(warmup):
        engine.update("warmup", pool[t % len(pool)], t / fps)
    synchronize(device)
    engine.reset()
    reports = []
    for length in lengths:
        engine.reset()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        latency, states = [], []
        start_total = time.perf_counter()
        interval_start = time.time()
        for t in range(length):
            synchronize(device)
            start = time.perf_counter_ns()
            engine.update("stream", pool[t % len(pool)], t / fps)
            synchronize(device)
            latency.append((time.perf_counter_ns() - start) / 1e6)
            if t % max(1, length // 100) == 0 or t == length - 1:
                states.append({"step": t + 1, "state_bytes": engine.memory_bytes()})
        elapsed = time.perf_counter() - start_total
        interval_end = time.time()
        # getrusage reports bytes on macOS and KiB on Linux; process lifetime high-water mark.
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        report = {
            "stream_length": length,
            "input_fps": fps,
            "mean_latency_ms": float(np.mean(latency)),
            "interval_start_unix": interval_start,
            "interval_end_unix": interval_end,
            "p50_latency_ms": float(np.quantile(latency, 0.5)),
            "p95_latency_ms": float(np.quantile(latency, 0.95)),
            "fps": 1000 / float(np.mean(latency)),
            "total_seconds": elapsed,
            "meets_realtime": 1000 / float(np.mean(latency)) >= fps,
            "state_bytes": engine.memory_bytes(),
            "state_scaling": states,
            "peak_process_rss_bytes": int(peak_rss),
            "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None,
            "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device))
            if device.type == "cuda"
            else None,
            "power_watts": None,
            "energy_joules_per_frame": None,
            "power_note": "Use measured rail logs and integrate over the profiling interval; values are never inferred.",
            "model": model.description(),
            "protocol": protocol or {"mode": "stream"},
        }
        reports.append(report)
        np.save(output / f"latency_{length}.npy", np.array(latency))
    payload = {
        "measurements": reports,
        "provenance": provenance(),
        "scope": "temporal_head_only",
        "hardware_label": hardware_label,
        "timing": "Synchronized wall time including streaming API; input features resident on device; excludes decode/encoder.",
        "rss_scope": "Process lifetime high-water mark, includes model/feature pool; run each architecture in a separate process.",
        "input": "supplied cached features"
        if feature_pool is not None
        else "synthetic repeated features; efficiency only",
    }
    write_json(output / "benchmark.json", payload)
    return payload
