"""Attach measured board rail power to timestamped profiling intervals."""

import json
from pathlib import Path

from poultry.common import read_json, write_json


def integrate(samples, start, end):
    if end <= start:
        raise ValueError("Power interval must have positive duration")
    samples = sorted(samples, key=lambda row: row["timestamp"])
    energy, coverage = 0.0, 0.0
    for a, b in zip(samples, samples[1:]):
        left, right = max(start, a["timestamp"]), min(end, b["timestamp"])
        if right > left:
            energy += a["watts"] * (right - left)
            coverage += right - left
    return {
        "joules": energy,
        "coverage_fraction": coverage / (end - start),
        "mean_watts_observed": energy / coverage if coverage else None,
    }


def attach_power(profile_root, samples_path):
    profile_root = Path(profile_root)
    samples = [json.loads(line) for line in Path(samples_path).read_text().splitlines() if line]
    if len(samples) < 2:
        raise ValueError("At least two timestamped power samples are required")
    benchmark = profile_root / "benchmark.json"
    path = benchmark if benchmark.is_file() else profile_root / "live_profile.json"
    payload = read_json(path)
    intervals = payload["measurements"] if benchmark.is_file() else [payload]
    for row in intervals:
        result = integrate(samples, row["interval_start_unix"], row["interval_end_unix"])
        row["power_measurement"] = result
        row["power_rail"] = samples[0].get("rail")
        row["power_samples_source"] = str(samples_path)
        if result["coverage_fraction"] >= 0.99:
            row["power_watts"] = result["mean_watts_observed"]
            row["energy_joules_per_frame"] = result["joules"] / row.get(
                "stream_length", row.get("bird_observations")
            )
        else:
            row["power_watts"] = row["energy_joules_per_frame"] = None
    write_json(path, payload)
    return payload
