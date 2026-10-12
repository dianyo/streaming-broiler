from __future__ import annotations

from pathlib import Path

import numpy as np

from poultry.common import IGNORE, read_json, write_json
from poultry.data.store import load_manifest, load_sequence
from poultry.data.labels import out_of_sight_ids
from poultry.evaluation.metrics import segments


def distribution(values):
    return (
        {
            "count": len(values),
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": float(np.mean(values)),
            "p50": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
        }
        if values
        else {"count": 0}
    )


def audit(root, output, plots=False):
    root, output = Path(root), Path(output)
    manifest, schema = load_manifest(root), read_json(root / "label_schema.json")
    names = schema["actions"]
    frame_counts = np.zeros(len(names), dtype=np.int64)
    segment_counts = np.zeros(len(names), dtype=np.int64)
    durations = [[] for _ in names]
    lengths, transitions = [], {}
    per_split = {s: np.zeros(len(names), dtype=np.int64) for s in ("train", "val", "test")}
    ignored, total = 0, 0
    timelines = []
    for row in manifest["sequences"]:
        seq = load_sequence(root, row)
        labels = seq["labels"]
        valid = labels != IGNORE
        counts = np.bincount(labels[valid], minlength=len(names))
        frame_counts += counts
        per_split[row["split"]] += counts
        total += len(labels)
        ignored += int((~valid).sum())
        length = len(labels) / manifest["sample_fps"]
        lengths.append(length)
        segs = segments(labels, (IGNORE,))
        for label, start, end in segs:
            segment_counts[label] += 1
            durations[label].append((end - start) / manifest["sample_fps"])
        transitions[row["sequence_id"]] = int(
            np.sum(valid[1:] & valid[:-1] & (labels[1:] != labels[:-1]))
        )
        if len(timelines) < 6:
            timelines.append((row["sequence_id"], labels))
    nonzero = frame_counts[frame_counts > 0]
    oos = out_of_sight_ids(schema)
    report = {
        "dataset_version": manifest["dataset_version"],
        "source_fingerprint": manifest["source_fingerprint"],
        "split_definition": manifest["split_definition"],
        "sample_fps": manifest["sample_fps"],
        "video_count": len(set(r["video_stem"] for r in manifest["sequences"])),
        "tracked_birds": len(set(r["track_key"] for r in manifest["sequences"])),
        "usable_sequences": len(lengths),
        "total_sampled_frames": total,
        "ignored_frames": ignored,
        "out_of_sight_fraction": float(frame_counts[oos].sum() / max(1, total - ignored))
        if oos
        else None,
        "sequence_seconds": distribution(lengths),
        "sequence_lengths": lengths,
        "per_class": {
            name: {
                "frames": int(frame_counts[i]),
                "segments": int(segment_counts[i]),
                "duration_seconds": distribution(durations[i]),
            }
            for i, name in enumerate(names)
        },
        "per_split_class_counts": {s: counts.tolist() for s, counts in per_split.items()},
        "behavior_durations": durations,
        "transitions_per_sequence": transitions,
        "imbalance_max_min_nonzero": float(nonzero.max() / nonzero.min()) if len(nonzero) else None,
        "filtering": read_json(root / "filtering_report.json"),
    }
    write_json(output / "dataset_statistics.json", report)
    if plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for filename, values, histogram in (
            ("class_frequency", frame_counts, False),
            ("sequence_length", lengths, True),
            ("behavior_duration", [v for ds in durations for v in ds], True),
        ):
            fig, ax = plt.subplots(figsize=(12, 5))
            if histogram:
                ax.hist(values, bins=50)
                ax.set_xlabel("Duration (seconds)")
            else:
                ax.bar(np.arange(len(names)), values)
                ax.set_xticks(np.arange(len(names)), names, rotation=75, ha="right")
                ax.set_ylabel("Sampled frames")
            fig.tight_layout()
            fig.savefig(output / f"{filename}.png", dpi=180)
            plt.close(fig)
        fig, axes = plt.subplots(len(timelines), 1, figsize=(14, 2 * len(timelines)), squeeze=False)
        cmap = plt.get_cmap("turbo", max(1, len(names))).copy()
        cmap.set_bad("#d4d4d4")
        for ax, (seq_id, labels) in zip(axes.flat, timelines):
            image = ax.imshow(
                np.ma.masked_equal(labels[None], IGNORE),
                aspect="auto",
                interpolation="nearest",
                vmin=-0.5,
                vmax=len(names) - 0.5,
                cmap=cmap,
            )
            ax.set_title(seq_id, fontsize=8)
            ax.set_xlabel(f"Sample index ({manifest['sample_fps']} Hz)")
            ax.set_yticks([])
        fig.colorbar(image, ax=list(axes.flat), ticks=list(range(len(names)))).ax.set_yticklabels(
            names, fontsize=7
        )
        fig.subplots_adjust(right=0.78, hspace=0.7)
        fig.savefig(output / "example_timelines.png", dpi=180)
        plt.close(fig)
    return report
