"""Generate paper CSV tables and static figures from measured artifacts only."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from poultry.common import read_json, write_json


def csv_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def report(root, output, plots=False, split="test"):
    root, output = Path(root), Path(output)
    evaluations = [(path, read_json(path)) for path in sorted(root.rglob("evaluation.json"))]
    evaluations = [(path, value) for path, value in evaluations if value["split"] == split]
    if (
        not evaluations
        and not list(root.rglob("benchmark.json"))
        and not list(root.rglob("live_profile.json"))
        and not list(root.rglob("dataset_statistics.json"))
    ):
        raise ValueError(f"No evaluations, measurements or dataset audit under {root}")
    contracts = {(value["feature_contract_hash"], value["split_hash"]) for _, value in evaluations}
    if len(contracts) > 1:
        raise ValueError(
            "Refusing to aggregate different feature caches or splits; report each comparison separately"
        )
    grouped = defaultdict(list)
    metric_names = (
        "macro_f1",
        "accuracy",
        "edit",
        "segment_f1_10",
        "segment_f1_25",
        "segment_f1_50",
    )
    for path, value in evaluations:
        protocol = {k: v for k, v in value["protocol"].items() if k != "seed"}
        controls = {
            k: v
            for k, v in value.get("training_config", {}).items()
            if k not in ("seed", "cpu_threads")
        }
        group = (
            value["model"]["family"],
            value["model"]["parameters"],
            json.dumps(protocol, sort_keys=True),
            json.dumps(controls, sort_keys=True),
            value.get("oracle_occlusion_reset_seconds"),
            json.dumps(value["model"]["config"], sort_keys=True),
        )
        grouped[group].append((path, value))
    table = []
    for (
        family,
        params,
        protocol,
        controls,
        oracle_reset,
        model_config,
    ), members in grouped.items():
        seeds = [value.get("training_config", {}).get("seed") for _, value in members]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed results for {family}/{protocol}; narrow --root")
        row = {
            "model": family,
            "dataset_version": members[0][1].get("dataset_version"),
            "sample_fps": members[0][1]["sample_fps"],
            "parameters": params,
            "protocol": protocol,
            "training_controls": controls,
            "model_config": model_config,
            "oracle_occlusion_reset_seconds": oracle_reset,
            "seeds": len(members),
            "seed_ids": json.dumps(seeds),
        }
        for name in metric_names:
            values = [value["metrics"][name] for _, value in members]
            row[name + "_mean"] = float(np.mean(values))
            row[name + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        table.append(row)
    output.mkdir(parents=True, exist_ok=True)
    csv_table(output / "table2_quality.csv", table)
    per_class = []
    for group, members in grouped.items():
        for i, name in enumerate(members[0][1]["label_schema"]["actions"]):
            values = [value["metrics"]["per_class_f1"][i] for _, value in members]
            per_class.append(
                {
                    "model": group[0],
                    "parameters": group[1],
                    "protocol": group[2],
                    "class": name,
                    "f1_mean": float(np.mean(values)),
                    "f1_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0,
                    "test_frames": members[0][1]["metrics"]["per_class_support"][i],
                }
            )
    csv_table(output / "table5_per_class.csv", per_class)
    efficiency = []
    for path in sorted(root.rglob("benchmark.json")):
        result = read_json(path)
        for row in result["measurements"]:
            efficiency.append(
                {
                    "model": row["model"]["family"],
                    "parameters": row["model"]["parameters"],
                    "stream_length": row["stream_length"],
                    "state_bytes": row["state_bytes"],
                    "mean_latency_ms": row["mean_latency_ms"],
                    "p50_latency_ms": row["p50_latency_ms"],
                    "p95_latency_ms": row["p95_latency_ms"],
                    "fps": row["fps"],
                    "peak_gpu_bytes": row["peak_gpu_allocated_bytes"],
                    "peak_rss_bytes": row["peak_process_rss_bytes"],
                    "power_watts": row["power_watts"],
                    "energy_joules_per_frame": row["energy_joules_per_frame"],
                    "scope": result["scope"],
                    "hardware": result.get("hardware_label") or result["provenance"].get("gpu"),
                    "protocol": json.dumps(row["protocol"], sort_keys=True),
                    "source": str(path),
                }
            )
    csv_table(output / "table3_streaming.csv", efficiency)
    device_rows = [row for row in efficiency if row["hardware"] == "jetson-orin-nano"]
    for path in sorted(root.rglob("live_profile.json")):
        live = read_json(path)
        if live.get("hardware_label") == "jetson-orin-nano":
            device_rows.append(
                {
                    "model": live["model"]["family"],
                    "parameters": live["model"]["parameters"],
                    "scope": live["scope"],
                    "hardware": live["hardware_label"],
                    "mean_latency_ms": live["full_mean_ms_per_bird_observation"],
                    "fps": live["bird_observations_per_second"],
                    "sampled_video_frames_per_second": live["sampled_video_frames_per_second"],
                    "state_bytes": live["peak_active_temporal_state_bytes"],
                    "peak_gpu_bytes": live["peak_gpu_allocated_bytes"],
                    "peak_rss_bytes": live["peak_process_rss_bytes"],
                    "power_watts": live["power_watts"],
                    "energy_joules_per_frame": live["energy_joules_per_frame"],
                    "source": str(path),
                    "latency_unit": "Full pipeline elapsed per bird observation, includes decode and output I/O",
                }
            )
    csv_table(
        output / "table4_device.csv",
        device_rows,
    )
    dataset_rows = []
    for path in sorted(root.rglob("dataset_statistics.json")):
        statistics = read_json(path)
        for name, row in statistics["per_class"].items():
            dataset_rows.append(
                {
                    "class": name,
                    "frames": row["frames"],
                    "segments": row["segments"],
                    "mean_duration_seconds": row["duration_seconds"].get("mean"),
                    "source": str(path),
                }
            )
    csv_table(output / "table1_dataset.csv", dataset_rows)
    write_json(
        output / "report_manifest.json",
        {
            "evaluations": [str(p) for p, _ in evaluations],
            "quality_rows": table,
            "efficiency_rows": efficiency,
            "split": split,
            "contracts": [list(c) for c in contracts],
            "unmeasured_values": "null/empty; no synthetic results are reported as real dataset or device measurements",
        },
    )
    if plots:
        plot_reports(output, table, efficiency, evaluations, root)
    return table


def plot_reports(output, quality, efficiency, evaluations, root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mode in ("replay_window", "periodic_reset", "cached_window"):
        rows = [r for r in quality if json.loads(r["protocol"])["mode"] == mode]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for family in sorted(set(r["model"] for r in rows)):
            members = sorted(
                (r for r in rows if r["model"] == family),
                key=lambda r: json.loads(r["protocol"]).get(
                    "seconds", json.loads(r["protocol"]).get("steps", 0) / r["sample_fps"]
                ),
            )
            x = [
                json.loads(r["protocol"]).get(
                    "seconds", json.loads(r["protocol"]).get("steps", 0) / r["sample_fps"]
                )
                for r in members
            ]
            ax.errorbar(
                x,
                [r["macro_f1_mean"] for r in members],
                yerr=[r["macro_f1_std"] for r in members],
                marker="o",
                label=family,
            )
        ax.set(xlabel="Configured seconds", ylabel="Macro-F1 (%)", title=mode.replace("_", " "))
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"accuracy_{mode}.png", dpi=200)
        plt.close(fig)
    for metric, ylabel in (
        ("state_bytes", "State bytes"),
        ("mean_latency_ms", "Latency per frame (ms)"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        groups = defaultdict(list)
        for row in efficiency:
            groups[(row["model"], row["protocol"], row["hardware"], row["scope"])].append(row)
        for (family, protocol, hardware, scope), members in groups.items():
            members.sort(key=lambda r: r["stream_length"])
            ax.plot(
                [r["stream_length"] for r in members],
                [r[metric] for r in members],
                marker="o",
                label=f"{family} {json.loads(protocol)['mode']}",
            )
        ax.set(xlabel="Stream length (frames)", ylabel=ylabel)
        if groups:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / f"stream_scaling_{metric}.png", dpi=200)
        plt.close(fig)
    # Build the context-size efficiency plots separately from stream-length scaling.
    for metric in ("state_bytes", "mean_latency_ms"):
        groups = defaultdict(list)
        for row in efficiency:
            protocol = json.loads(row["protocol"])
            if "seconds" in protocol:
                groups[(row["model"], protocol["mode"])].append((protocol["seconds"], row[metric]))
        if groups:
            fig, ax = plt.subplots(figsize=(7, 4))
            for (family, mode), values in groups.items():
                collapsed = defaultdict(list)
                for seconds, value in values:
                    collapsed[seconds].append(value)
                x = sorted(collapsed)
                ax.plot(x, [np.mean(collapsed[v]) for v in x], "o-", label=f"{family} {mode}")
            ax.set(xlabel="Configured context/reset seconds", ylabel=metric)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(output / f"context_{metric}.png", dpi=200)
            plt.close(fig)
    # Compare identical sequences for seed 0, including the worst errors.
    selected = {}
    for path, value in evaluations:
        if (
            value["protocol"]["mode"] == "stream"
            and value.get("training_config", {}).get("seed", 0) == 0
        ):
            selected.setdefault(value["model"]["family"], (path, value))
    if selected:
        first = next(iter(selected.values()))[1]
        hardest = sorted(
            first["metrics"]["per_sequence"],
            key=lambda sid: first["metrics"]["per_sequence"][sid]["accuracy"] or 0,
        )[:4]
        for index, sid in enumerate(hardest):
            lines, labels = [], []
            for family, (path, value) in selected.items():
                row = next((r for r in value["sequences"] if r["sequence_id"] == sid), None)
                if row:
                    with np.load(
                        path.parent / row["prediction_file"], allow_pickle=False
                    ) as arrays:
                        if not lines:
                            lines.append(arrays["labels"])
                            labels.append("ground truth")
                        lines.append(arrays["predicted"])
                        labels.append(family)
            fig, ax = plt.subplots(figsize=(14, 2 + len(lines) * 0.35))
            names = first["label_schema"]["actions"]
            cmap = plt.get_cmap("turbo", max(1, len(names))).copy()
            cmap.set_bad("#d4d4d4")
            image = ax.imshow(
                np.ma.masked_equal(np.stack(lines), -100),
                interpolation="nearest",
                aspect="auto",
                cmap=cmap,
                vmin=-0.5,
                vmax=len(names) - 0.5,
            )
            colorbar = fig.colorbar(image, ax=ax, ticks=list(range(len(names))))
            colorbar.ax.set_yticklabels(names, fontsize=7)
            ax.set_yticks(range(len(labels)), labels)
            ax.set(xlabel=f"Sample index ({first['sample_fps']} Hz)", title=sid)
            fig.tight_layout()
            fig.savefig(output / f"error_timeline_{index}.png", dpi=200)
            plt.close(fig)
    for index, path in enumerate(sorted(root.rglob("analysis.json"))):
        analysis = read_json(path)
        buckets = ("short", "medium", "long")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(
            buckets, [analysis["occlusion_subsets"][b]["macro_f1_present"] for b in buckets]
        )
        axes[0].set(xlabel="Occlusion duration bucket", ylabel="Present-class macro-F1 (%)")
        events = [
            e
            for e in analysis["occlusion_events"]
            if e["recovery_seconds"] is not None and e["visible_reappearance"]
        ]
        axes[1].scatter(
            [e["duration_seconds"] for e in events],
            [e["recovery_seconds"] for e in events],
            alpha=0.5,
        )
        axes[1].set(xlabel="Occlusion seconds", ylabel="Recovery seconds (matched only)")
        fig.suptitle(
            f"{path.parent.name}: {sum(e['censored'] for e in analysis['occlusion_events'])} censored events"
        )
        fig.tight_layout()
        fig.savefig(output / f"occlusion_recovery_{index}.png", dpi=200)
        plt.close(fig)
