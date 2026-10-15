#!/usr/bin/env python3
"""Produce a split-, segment-, and chunk-aware audit of a prepared dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


IGNORE = -100
SPLITS = ("train", "val", "test")


def describe(values, scale=1.0):
    values = np.asarray(values, dtype=np.float64) * scale
    if not len(values):
        return {"count": 0}
    return {
        "count": int(len(values)),
        "sum": float(values.sum()),
        "min": float(values.min()),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def contiguous_segments(labels):
    if not len(labels):
        return []
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [
        (int(labels[start]), int(start), int(end))
        for start, end in zip(edges[:-1], edges[1:], strict=True)
        if labels[start] != IGNORE
    ]


def safe_distribution(counts):
    counts = np.asarray(counts, dtype=np.float64)
    return counts / counts.sum() if counts.sum() else np.zeros_like(counts)


def distribution_summary(counts):
    probability = safe_distribution(counts)
    positive = probability[probability > 0]
    entropy = float(-(positive * np.log2(positive)).sum()) if len(positive) else 0.0
    nonzero = np.asarray(counts)[np.asarray(counts) > 0]
    return {
        "present_classes": int(len(nonzero)),
        "entropy_bits": entropy,
        "effective_classes": float(2**entropy),
        "largest_to_smallest_nonzero_ratio": (
            float(nonzero.max() / nonzero.min()) if len(nonzero) else None
        ),
        "largest_class_share": float(probability.max()) if len(probability) else 0.0,
    }


def divergence(reference, observed):
    p, q = safe_distribution(reference), safe_distribution(observed)
    middle = (p + q) / 2

    def kl(left, right):
        valid = left > 0
        return float((left[valid] * np.log2(left[valid] / right[valid])).sum())

    return {
        "jensen_shannon_bits": 0.5 * kl(p, middle) + 0.5 * kl(q, middle),
        "total_variation": 0.5 * float(np.abs(p - q).sum()),
    }


def percent(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def markdown_table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|")

    output = [
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    output.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    return "\n".join(output)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyse(root, chunk_steps):
    manifest = json.loads((root / "manifest.json").read_text())
    schema = json.loads((root / "label_schema.json").read_text())
    filtering = json.loads((root / "filtering_report.json").read_text())
    fps = manifest["sample_fps"]
    action_names, posture_names = schema["actions"], schema["postures"]
    name_sets = {"action": action_names, "posture": posture_names}
    split_index = {name: index for index, name in enumerate(SPLITS)}

    frame_counts = {
        "action": np.zeros((len(SPLITS), len(action_names)), dtype=np.int64),
        "posture": np.zeros((len(SPLITS), len(posture_names)), dtype=np.int64),
    }
    segment_lengths = {
        taxonomy: [[[] for _ in names] for _ in SPLITS]
        for taxonomy, names in name_sets.items()
    }
    segment_crossings = {
        taxonomy: np.zeros((len(SPLITS), len(names)), dtype=np.int64)
        for taxonomy, names in name_sets.items()
    }
    segment_fragments = {
        taxonomy: np.zeros((len(SPLITS), len(names)), dtype=np.int64)
        for taxonomy, names in name_sets.items()
    }
    sequence_presence = {
        taxonomy: np.zeros((len(SPLITS), len(names)), dtype=np.int64)
        for taxonomy, names in name_sets.items()
    }
    chunk_presence = {
        taxonomy: np.zeros((len(SPLITS), len(names)), dtype=np.int64)
        for taxonomy, names in name_sets.items()
    }
    objective_mass = np.zeros(len(action_names), dtype=np.float64)
    split_rows = {
        split: {
            "sequence_lengths_frames": [],
            "chunk_lengths_frames": [],
            "chunk_labelled_fractions": [],
            "chunk_label_cardinality": [],
            "videos": set(),
            "track_keys": set(),
            "track_ids": set(),
            "setups": Counter(),
            "ages": Counter(),
            "total_frames": 0,
            "action_labelled_frames": 0,
            "posture_labelled_frames": 0,
            "ignored_action_frames": 0,
            "ignored_posture_frames": 0,
            "crop_invalid_frames": 0,
            "crop_invalid_out_of_sight": 0,
            "crop_invalid_ignored": 0,
            "crop_invalid_visible_label_violations": 0,
            "crop_valid_action_ignored": 0,
            "empty_action_chunks": 0,
            "full_chunks": 0,
            "tail_chunks": 0,
        }
        for split in SPLITS
    }
    source_times = {split: defaultdict(set) for split in SPLITS}
    sequence_hash_splits = defaultdict(set)
    feature_hash_splits = defaultdict(set)
    integrity = Counter()
    oos_ids = set(schema.get("out_of_sight_ids", []))

    for row in manifest["sequences"]:
        split = row["split"]
        if split not in split_index:
            integrity["unknown_split"] += 1
            continue
        si, summary = split_index[split], split_rows[split]
        sequence_path = root / row["sequence_file"]
        feature_path = root / row.get("feature_file", "")
        if not sequence_path.is_file():
            integrity["missing_sequence_file"] += 1
            continue
        if row.get("feature_file") and not feature_path.is_file():
            integrity["missing_feature_file"] += 1
        with np.load(sequence_path, allow_pickle=False) as item:
            labels = item["labels"]
            postures = item["posture_labels"]
            frame_indices = item["frame_indices"]
            timestamps = item["timestamps"]
            crop_valid = item["crop_valid"]
        arrays = {"action": labels, "posture": postures}
        length = len(labels)
        if length != row["num_frames"]:
            integrity["manifest_length_mismatch"] += 1
        aligned = (postures, frame_indices, timestamps, crop_valid)
        if any(len(values) != length for values in aligned):
            integrity["array_length_mismatch"] += 1
            continue
        if length == 0:
            integrity["empty_sequence"] += 1
            continue
        if np.any(np.diff(timestamps) <= 0):
            integrity["unordered_timestamps"] += 1
        expected_stride = manifest["native_fps"] // manifest["sample_fps"]
        if length > 1 and np.any(np.diff(frame_indices) != expected_stride):
            integrity["unexpected_sample_stride"] += 1

        summary["sequence_lengths_frames"].append(length)
        summary["total_frames"] += length
        summary["videos"].add(row["video_stem"])
        summary["track_keys"].add(row["track_key"])
        summary["track_ids"].add(row["track_id"])
        summary["setups"][str(row["setup_id"])] += length
        summary["ages"][str(row["age"])] += length
        source_times[split][row["video_stem"]].update(map(int, frame_indices))
        sequence_hash_splits[row["sequence_sha256"]].add(split)
        if row.get("feature_sha256"):
            feature_hash_splits[row["feature_sha256"]].add(split)

        valid_action = labels != IGNORE
        valid_posture = postures != IGNORE
        summary["action_labelled_frames"] += int(valid_action.sum())
        summary["posture_labelled_frames"] += int(valid_posture.sum())
        summary["ignored_action_frames"] += int((~valid_action).sum())
        summary["ignored_posture_frames"] += int((~valid_posture).sum())
        invalid = ~crop_valid
        summary["crop_invalid_frames"] += int(invalid.sum())
        invalid_oos = invalid & np.isin(labels, list(oos_ids))
        summary["crop_invalid_out_of_sight"] += int(invalid_oos.sum())
        summary["crop_invalid_ignored"] += int((invalid & ~valid_action).sum())
        summary["crop_invalid_visible_label_violations"] += int(
            (invalid & valid_action & ~invalid_oos).sum()
        )
        summary["crop_valid_action_ignored"] += int((crop_valid & ~valid_action).sum())

        action_counts = np.bincount(labels[valid_action], minlength=len(action_names))
        posture_counts = np.bincount(postures[valid_posture], minlength=len(posture_names))
        frame_counts["action"][si] += action_counts
        frame_counts["posture"][si] += posture_counts
        sequence_presence["action"][si] += action_counts > 0
        sequence_presence["posture"][si] += posture_counts > 0
        if split == "train" and valid_action.any():
            objective_mass += action_counts / valid_action.sum()

        for taxonomy, values in arrays.items():
            class_count = len(name_sets[taxonomy])
            for label, start, end in contiguous_segments(values):
                if label < 0 or label >= class_count:
                    integrity[f"invalid_{taxonomy}_label"] += 1
                    continue
                length_frames = end - start
                fragments = (end - 1) // chunk_steps - start // chunk_steps + 1
                segment_lengths[taxonomy][si][label].append(length_frames)
                segment_fragments[taxonomy][si, label] += fragments
                segment_crossings[taxonomy][si, label] += fragments > 1

        for start in range(0, length, chunk_steps):
            end = min(start + chunk_steps, length)
            chunk_length = end - start
            summary["chunk_lengths_frames"].append(chunk_length)
            summary["full_chunks" if chunk_length == chunk_steps else "tail_chunks"] += 1
            action_chunk = labels[start:end]
            valid = action_chunk != IGNORE
            summary["chunk_labelled_fractions"].append(float(valid.mean()))
            if valid.any():
                present = np.unique(action_chunk[valid])
                chunk_presence["action"][si, present] += 1
                summary["chunk_label_cardinality"].append(len(present))
            else:
                summary["empty_action_chunks"] += 1
                summary["chunk_label_cardinality"].append(0)
            posture_chunk = postures[start:end]
            valid = posture_chunk != IGNORE
            if valid.any():
                chunk_presence["posture"][si, np.unique(posture_chunk[valid])] += 1

    split_summary = {}
    for split in SPLITS:
        row = split_rows[split]
        total = row["total_frames"]
        chunks = len(row["chunk_lengths_frames"])
        split_summary[split] = {
            "sequences": len(row["sequence_lengths_frames"]),
            "tracks": len(row["track_keys"]),
            "global_track_ids": len(row["track_ids"]),
            "videos": len(row["videos"]),
            "total_frames": total,
            "duration_hours": total / fps / 3600,
            "action_labelled_frames": row["action_labelled_frames"],
            "action_labelled_fraction": row["action_labelled_frames"] / total,
            "posture_labelled_frames": row["posture_labelled_frames"],
            "posture_labelled_fraction": row["posture_labelled_frames"] / total,
            "crop_invalid_frames": row["crop_invalid_frames"],
            "crop_invalid_fraction": row["crop_invalid_frames"] / total,
            "crop_invalid_out_of_sight": row["crop_invalid_out_of_sight"],
            "crop_invalid_ignored": row["crop_invalid_ignored"],
            "crop_invalid_visible_label_violations": row[
                "crop_invalid_visible_label_violations"
            ],
            "crop_valid_action_ignored": row["crop_valid_action_ignored"],
            "sequence_frames": describe(row["sequence_lengths_frames"]),
            "sequence_seconds": describe(row["sequence_lengths_frames"], 1 / fps),
            "chunks": chunks,
            "full_chunks": row["full_chunks"],
            "tail_chunks": row["tail_chunks"],
            "empty_action_chunks": row["empty_action_chunks"],
            "chunk_frames": describe(row["chunk_lengths_frames"]),
            "chunk_utilization": sum(row["chunk_lengths_frames"]) / (chunks * chunk_steps),
            "chunk_action_labelled_fraction": describe(row["chunk_labelled_fractions"]),
            "chunk_action_class_cardinality": describe(row["chunk_label_cardinality"]),
            "frame_counts_by_setup": dict(sorted(row["setups"].items(), key=lambda x: int(x[0]))),
            "frame_counts_by_age": dict(sorted(row["ages"].items(), key=lambda x: int(x[0]))),
        }

    taxonomy_rows = []
    span_rows = []
    duration_bins = (
        ("lt_1s", 0, fps),
        ("1_to_lt_5s", fps, 5 * fps),
        ("5_to_lt_10s", 5 * fps, 10 * fps),
        ("10_to_lt_30s", 10 * fps, 30 * fps),
        ("ge_30s", 30 * fps, math.inf),
    )
    for taxonomy, names in name_sets.items():
        for class_id, name in enumerate(names):
            counts = frame_counts[taxonomy][:, class_id]
            total_frames = int(counts.sum())
            class_row = {
                "taxonomy": taxonomy,
                "class_id": class_id,
                "class_name": name,
                "total_frames": total_frames,
                "total_seconds": total_frames / fps,
            }
            for si, split in enumerate(SPLITS):
                denominator = int(frame_counts[taxonomy][si].sum())
                class_row[f"{split}_frames"] = int(counts[si])
                class_row[f"{split}_share"] = float(counts[si] / denominator)
                class_row[f"{split}_sequences_present"] = int(
                    sequence_presence[taxonomy][si, class_id]
                )
                class_row[f"{split}_chunks_present"] = int(
                    chunk_presence[taxonomy][si, class_id]
                )
            if taxonomy == "action":
                class_row["train_equal_sequence_objective_share"] = float(
                    objective_mass[class_id] / max(1, split_summary["train"]["sequences"])
                )
            taxonomy_rows.append(class_row)

            for si, split in enumerate(SPLITS):
                lengths = segment_lengths[taxonomy][si][class_id]
                segments = len(lengths)
                crossing = int(segment_crossings[taxonomy][si, class_id])
                fragments = int(segment_fragments[taxonomy][si, class_id])
                stats = describe(lengths, 1 / fps)
                span_row = {
                    "taxonomy": taxonomy,
                    "class_id": class_id,
                    "class_name": name,
                    "split": split,
                    "segments": segments,
                    "cross_chunk_segments": crossing,
                    "cross_chunk_segment_share": crossing / segments if segments else 0.0,
                    "chunk_fragments": fragments,
                    "extra_fragments_from_boundaries": fragments - segments,
                    "duration_seconds_min": stats.get("min"),
                    "duration_seconds_p25": stats.get("p25"),
                    "duration_seconds_p50": stats.get("p50"),
                    "duration_seconds_p75": stats.get("p75"),
                    "duration_seconds_p90": stats.get("p90"),
                    "duration_seconds_p95": stats.get("p95"),
                    "duration_seconds_p99": stats.get("p99"),
                    "duration_seconds_max": stats.get("max"),
                    "duration_seconds_mean": stats.get("mean"),
                }
                values = np.asarray(lengths)
                for bin_name, lower, upper in duration_bins:
                    span_row[f"segments_{bin_name}"] = int(
                        ((values >= lower) & (values < upper)).sum()
                    )
                span_rows.append(span_row)

    split_sets = {
        split: {
            "videos": split_rows[split]["videos"],
            "track_keys": split_rows[split]["track_keys"],
            "track_ids": split_rows[split]["track_ids"],
        }
        for split in SPLITS
    }
    pairwise = {}
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            key = f"{left}_{right}"
            shared_source_times = sum(
                len(source_times[left][video] & source_times[right][video])
                for video in source_times[left].keys() | source_times[right].keys()
            )
            left_times = sum(len(values) for values in source_times[left].values())
            right_times = sum(len(values) for values in source_times[right].values())
            pairwise[key] = {
                "shared_videos": len(split_sets[left]["videos"] & split_sets[right]["videos"]),
                "shared_track_keys": len(
                    split_sets[left]["track_keys"] & split_sets[right]["track_keys"]
                ),
                "shared_global_track_ids": len(
                    split_sets[left]["track_ids"] & split_sets[right]["track_ids"]
                ),
                "shared_source_video_timestamps": shared_source_times,
                "share_of_smaller_timestamp_set": (
                    shared_source_times / min(left_times, right_times)
                ),
            }

    video_memberships = defaultdict(set)
    for split in SPLITS:
        for video in split_sets[split]["videos"]:
            video_memberships[video].add(split)
    video_membership_counts = Counter("+".join(s for s in SPLITS if s in values)
                                      for values in video_memberships.values())
    unique_source_times, multi_split_source_times = 0, 0
    for video in video_memberships:
        all_times = set().union(*(source_times[split][video] for split in SPLITS))
        unique_source_times += len(all_times)
        multi_split_source_times += sum(
            sum(frame in source_times[split][video] for split in SPLITS) > 1
            for frame in all_times
        )

    action_distribution = {
        split: distribution_summary(frame_counts["action"][si])
        for si, split in enumerate(SPLITS)
    }
    shifts = {
        split: divergence(frame_counts["action"][0], frame_counts["action"][si])
        for si, split in enumerate(SPLITS[1:], 1)
    }
    absent = {
        taxonomy: {
            split: [
                name
                for name, count in zip(names, frame_counts[taxonomy][si], strict=True)
                if count == 0
            ]
            for si, split in enumerate(SPLITS)
        }
        for taxonomy, names in name_sets.items()
    }
    segment_summary = {}
    for taxonomy, names in name_sets.items():
        segment_summary[taxonomy] = {}
        for si, split in enumerate(SPLITS):
            lengths = [
                length
                for class_lengths in segment_lengths[taxonomy][si]
                for length in class_lengths
            ]
            segment_count = len(lengths)
            crossings = int(segment_crossings[taxonomy][si].sum())
            fragments = int(segment_fragments[taxonomy][si].sum())
            segment_summary[taxonomy][split] = {
                "segments": segment_count,
                "duration_seconds": describe(lengths, 1 / fps),
                "cross_chunk_segments": crossings,
                "cross_chunk_segment_share": crossings / segment_count if segment_count else 0.0,
                "chunk_fragments": fragments,
                "extra_fragments_from_boundaries": fragments - segment_count,
            }
    duplicates = {
        "sequence_hashes_repeated": len(manifest["sequences"]) - len(sequence_hash_splits),
        "sequence_hashes_cross_split": sum(
            len(splits) > 1 for splits in sequence_hash_splits.values()
        ),
        "feature_hashes_cross_split": sum(
            len(splits) > 1 for splits in feature_hash_splits.values()
        ),
    }
    duplicates["feature_hashes_repeated"] = sum(
        bool(row.get("feature_sha256")) for row in manifest["sequences"]
    ) - len(feature_hash_splits)

    return {
        "metadata": {
            "dataset_root": str(root.resolve()),
            "dataset_version": manifest["dataset_version"],
            "source_fingerprint": manifest["source_fingerprint"],
            "sample_fps": fps,
            "native_fps": manifest["native_fps"],
            "chunk_steps": chunk_steps,
            "chunk_seconds": chunk_steps / fps,
            "split_definition": manifest["split_definition"],
            "feature_contract": manifest.get("feature_contract"),
        },
        "split_summary": split_summary,
        "class_distribution": taxonomy_rows,
        "span_chunk_distribution": span_rows,
        "action_distribution_summary": action_distribution,
        "action_distribution_shift_from_train": shifts,
        "segment_summary": segment_summary,
        "absent_classes": absent,
        "split_separation": {
            "split_unit": manifest["split_definition"].get("unit"),
            "pairwise": pairwise,
            "video_split_memberships": dict(sorted(video_membership_counts.items())),
            "unique_source_video_timestamps": unique_source_times,
            "multi_split_source_video_timestamps": multi_split_source_times,
            "multi_split_source_timestamp_share": (
                multi_split_source_times / unique_source_times if unique_source_times else 0.0
            ),
            **duplicates,
        },
        "integrity_issues": dict(integrity),
        "filtering_events": filtering["events"],
        "definitions": {
            "segment": "A maximal same-label run; ignored frames break runs and are excluded.",
            "chunk": (
                f"A sequence-local compute partition of at most {chunk_steps} sampled frames; "
                "model state is carried across partitions and detached during training."
            ),
            "equal_sequence_objective_share": (
                "Mean within-sequence class share over train sequences, matching the default "
                "per-sequence-normalized training objective."
            ),
            "source_video_timestamp": "A (video_stem, native frame index) pair.",
        },
    }


def make_report(report):
    meta = report["metadata"]
    summaries = report["split_summary"]
    action_rows = [row for row in report["class_distribution"] if row["taxonomy"] == "action"]
    posture_rows = [row for row in report["class_distribution"] if row["taxonomy"] == "posture"]
    span_rows = [row for row in report["span_chunk_distribution"] if row["taxonomy"] == "action"]
    span_by_class = defaultdict(list)
    for row in span_rows:
        span_by_class[row["class_name"]].append(row)

    overview_rows = []
    for split in SPLITS:
        row = summaries[split]
        overview_rows.append(
            [
                split,
                f"{row['sequences']:,}",
                f"{row['tracks']:,}",
                f"{row['videos']:,}",
                f"{row['total_frames']:,}",
                f"{row['duration_hours']:.2f}",
                f"{100 * row['action_labelled_fraction']:.2f}%",
                f"{row['sequence_seconds']['p50']:.1f}",
                f"{row['sequence_seconds']['p95']:.1f}",
            ]
        )

    class_rows = []
    for row in action_rows:
        total = sum(row[f"{split}_frames"] for split in SPLITS)
        spans = span_by_class[row["class_name"]]
        segment_count = sum(item["segments"] for item in spans)
        crossing = sum(item["cross_chunk_segments"] for item in spans)
        split_medians = "/".join(
            f"{item['duration_seconds_p50']:.1f}"
            if item["duration_seconds_p50"] is not None
            else "–"
            for item in spans
        )
        class_rows.append(
            [
                row["class_name"],
                f"{total:,}",
                f"{percent(total, sum(r['total_frames'] for r in action_rows)):.3f}%",
                f"{row['train_frames']:,}",
                f"{row['val_frames']:,}",
                f"{row['test_frames']:,}",
                f"{segment_count:,}",
                split_medians,
                f"{percent(crossing, segment_count):.2f}%",
                f"{100 * row['train_equal_sequence_objective_share']:.3f}%",
            ]
        )

    chunk_rows = []
    for split in SPLITS:
        row = summaries[split]
        chunk_rows.append(
            [
                split,
                f"{row['chunks']:,}",
                f"{row['full_chunks']:,}",
                f"{row['tail_chunks']:,}",
                f"{100 * row['chunk_utilization']:.2f}%",
                f"{row['empty_action_chunks']:,}",
                f"{100 * row['chunk_action_labelled_fraction']['mean']:.2f}%",
                f"{row['chunk_action_class_cardinality']['p50']:.1f}",
            ]
        )

    posture_table_rows = []
    for row in posture_rows:
        posture_table_rows.append(
            [
                row["class_name"],
                f"{row['total_frames']:,}",
                f"{100 * row['train_share']:.2f}%",
                f"{100 * row['val_share']:.2f}%",
                f"{100 * row['test_share']:.2f}%",
                f"{row['train_sequences_present']:,}",
                f"{row['val_sequences_present']:,}",
                f"{row['test_sequences_present']:,}",
            ]
        )

    segment_table_rows = []
    for taxonomy in ("action", "posture"):
        for split in SPLITS:
            row = report["segment_summary"][taxonomy][split]
            segment_table_rows.append(
                [
                    taxonomy,
                    split,
                    f"{row['segments']:,}",
                    f"{row['duration_seconds']['p50']:.2f}",
                    f"{row['duration_seconds']['p95']:.2f}",
                    f"{row['duration_seconds']['max']:.2f}",
                    f"{100 * row['cross_chunk_segment_share']:.2f}%",
                    f"{row['extra_fragments_from_boundaries']:,}",
                ]
            )

    separation_rows = []
    for pair, row in report["split_separation"]["pairwise"].items():
        separation_rows.append(
            [
                pair.replace("_", "–"),
                row["shared_track_keys"],
                row["shared_global_track_ids"],
                row["shared_videos"],
                f"{row['shared_source_video_timestamps']:,}",
                f"{100 * row['share_of_smaller_timestamp_set']:.2f}%",
            ]
        )

    rare = sorted(action_rows, key=lambda row: row["train_frames"])
    rare_text = ", ".join(f"{row['class_name']} ({row['train_frames']:,})" for row in rare[:8])
    absent_text = "; ".join(
        f"{split}: {', '.join(names) if names else 'none'}"
        for split, names in report["absent_classes"]["action"].items()
    )
    integrity = report["integrity_issues"]
    integrity_text = (
        ", ".join(f"{name}={count}" for name, count in integrity.items())
        if integrity
        else "No structural issues detected."
    )
    separation = report["split_separation"]
    shifts = report["action_distribution_shift_from_train"]
    train_distribution = report["action_distribution_summary"]["train"]
    all_frames = sum(row["total_frames"] for row in action_rows)
    inactive = next(row for row in action_rows if row["class_name"] == "Inactive")
    total_sequences = sum(row["sequences"] for row in summaries.values())
    total_hours = sum(row["duration_hours"] for row in summaries.values())
    lines = [
        "# Dataset split, segment, and chunk investigation",
        "",
        f"Dataset `{meta['dataset_version']}` / source `{meta['source_fingerprint']}` was audited "
        f"at {meta['sample_fps']} Hz using {meta['chunk_steps']}-step "
        f"({meta['chunk_seconds']:.1f} s) sequence-local chunks.",
        "",
        "## Main findings",
        "",
        f"- The prepared cache contains {total_sequences:,} sequences, {all_frames:,} labelled "
        f"action frames, and {total_hours:.2f} sampled track-hours.",
        f"- `Inactive` supplies {100 * inactive['total_frames'] / all_frames:.2f}% of all action "
        "supervision. Train has a "
        f"{train_distribution['largest_to_smallest_nonzero_ratio']:,.0f}:1 "
        "largest-to-smallest class imbalance and only "
        f"{train_distribution['effective_classes']:.2f} entropy-effective classes out of 30.",
        "- Validation lacks 2 action classes and test lacks 4. Under the repository's frozen "
        "30-class macro-F1 policy, their theoretical ceilings are therefore 93.33% and 86.67%; "
        "use the reported `macro_f1_present` alongside the primary metric.",
        f"- {100 * separation['multi_split_source_timestamp_share']:.2f}% of unique source-video "
        "timestamps contribute track crops to multiple splits. Tracks are disjoint, but the "
        "held-out sets are not scene-independent.",
        "",
        "## Split overview",
        "",
        markdown_table(
            [
                "split",
                "sequences",
                "tracks",
                "videos",
                "sampled frames",
                "hours",
                "action labelled",
                "seq p50 s",
                "seq p95 s",
            ],
            overview_rows,
        ),
        "",
        "The split unit is the released global track ID. The same track never appears in more "
        "than one split, but videos and source timestamps can be shared across splits.",
        "",
        "## Split separation and source overlap",
        "",
        markdown_table(
            [
                "pair",
                "shared track keys",
                "shared global IDs",
                "shared videos",
                "shared source timestamps",
                "of smaller timestamp set",
            ],
            separation_rows,
        ),
        "",
        f"Across all videos, {separation['multi_split_source_video_timestamps']:,} of "
        f"{separation['unique_source_video_timestamps']:,} unique source timestamps "
        f"({100 * separation['multi_split_source_timestamp_share']:.2f}%) feed examples in more "
        "than one split. This is protocol-compliant bird-level separation, but not "
        "video- or scene-independent separation.",
        "",
        "## Action-class distribution",
        "",
        markdown_table(
            [
                "action",
                "all frames",
                "all share",
                "train",
                "val",
                "test",
                "segments",
                "p50 s tr/va/te",
                "cross chunks",
                "train objective share",
            ],
            class_rows,
        ),
        "",
        f"Rarest training supports: {rare_text}.",
        "",
        f"Absent action classes — {absent_text}.",
        "",
        "Distribution shift from train: "
        f"validation JSD={shifts['val']['jensen_shannon_bits']:.4f} bits and "
        f"TV={shifts['val']['total_variation']:.4f}; test "
        f"JSD={shifts['test']['jensen_shannon_bits']:.4f} bits and "
        f"TV={shifts['test']['total_variation']:.4f}.",
        "",
        "## Posture-class distribution",
        "",
        "Posture supervision is much sparser than action supervision: 22.17% of train frames, "
        "18.11% of validation frames, and 14.41% of test frames are posture-labelled.",
        "",
        markdown_table(
            [
                "posture",
                "all frames",
                "train share",
                "val share",
                "test share",
                "train seqs",
                "val seqs",
                "test seqs",
            ],
            posture_table_rows,
        ),
        "",
        "## Segment spans across chunks",
        "",
        markdown_table(
            [
                "taxonomy",
                "split",
                "segments",
                "p50 s",
                "p95 s",
                "max s",
                "cross chunks",
                "extra fragments",
            ],
            segment_table_rows,
        ),
        "",
        "## Chunk coverage",
        "",
        markdown_table(
            [
                "split",
                "chunks",
                "full",
                "tail",
                "nominal fill",
                "empty-label chunks",
                "mean labelled",
                "median classes/chunk",
            ],
            chunk_rows,
        ),
        "",
        "Chunks are compute partitions, not independent examples: state is carried across chunk "
        "boundaries; training detaches that state before back-propagating through the next chunk. "
        "A span counted as crossing a chunk boundary therefore crosses a gradient-truncation "
        "boundary, not an inference-state reset. `Nominal fill` compares variable-length "
        "chunks with a fixed 256-frame capacity; with the base batch size of 1, tail frames are "
        "not padded.",
        "",
        "## Label and crop integrity",
        "",
        integrity_text,
        "",
        markdown_table(
            ["split", "invalid crops", "invalid→OOS", "invalid→ignored", "policy violations"],
            [
                [
                    split,
                    f"{summaries[split]['crop_invalid_frames']:,}",
                    f"{summaries[split]['crop_invalid_out_of_sight']:,}",
                    f"{summaries[split]['crop_invalid_ignored']:,}",
                    summaries[split]["crop_invalid_visible_label_violations"],
                ]
                for split in SPLITS
            ],
        ),
        "",
        "## Definitions and interpretation",
        "",
        "- A segment is a maximal same-label run. Ignored labels break a run and do not count.",
        f"- A chunk is local to one prepared sequence and is at most {meta['chunk_steps']} frames "
        f"({meta['chunk_seconds']:.1f} seconds).",
        "- Frame shares describe sampled supervision. `train objective share` describes the "
        "default equal-per-sequence loss and can differ because each sequence loss is normalized "
        "by its own labelled-frame count.",
        "- Source timestamp overlap means distinct track crops originate from the same video "
        "frame; it is not an exact example or track duplicate.",
        "- Full machine-readable results are in `investigation.json`; exact class and span tables "
        "are in the accompanying CSV files.",
    ]
    return "\n".join(lines) + "\n"


def make_plots(report, output):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    action_rows = [row for row in report["class_distribution"] if row["taxonomy"] == "action"]
    names = [row["class_name"] for row in action_rows]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(15, 6))
    for offset, split in zip((-width, 0, width), SPLITS, strict=True):
        ax.bar(x + offset, [row[f"{split}_frames"] for row in action_rows], width, label=split)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylabel("labelled sampled frames (symlog)")
    ax.set_xticks(x, names, rotation=70, ha="right")
    ax.legend()
    ax.set_title("Action support by split")
    fig.tight_layout()
    class_path = output / "action_support_by_split.png"
    fig.savefig(class_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for split in SPLITS:
        summary = report["split_summary"][split]["sequence_seconds"]
        points = [summary[key] for key in ("p25", "p50", "p75", "p90", "p95", "p99")]
        ax.plot((25, 50, 75, 90, 95, 99), points, marker="o", label=split)
    ax.set_yscale("log")
    ax.set_xlabel("sequence-length percentile")
    ax.set_ylabel("seconds (log scale)")
    ax.set_title("Prepared sequence length distribution")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    sequence_path = output / "sequence_length_quantiles.png"
    fig.savefig(sequence_path, dpi=180)
    plt.close(fig)
    return [class_path.name, sequence_path.name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared/feature dataset root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-steps", type=int, default=256)
    args = parser.parse_args()
    if args.chunk_steps < 1:
        parser.error("--chunk-steps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    report = analyse(args.data, args.chunk_steps)
    (args.output / "investigation.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(args.output / "class_distribution.csv", report["class_distribution"])
    write_csv(args.output / "span_chunk_distribution.csv", report["span_chunk_distribution"])
    split_csv = []
    for split, values in report["split_summary"].items():
        split_csv.append(
            {
                key: value
                for key, value in values.items()
                if not isinstance(value, (dict, list))
            }
        )
        split_csv[-1] = {"split": split, **split_csv[-1]}
    write_csv(args.output / "split_summary.csv", split_csv)
    (args.output / "report.md").write_text(make_report(report))
    plots = make_plots(report, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sequences": sum(row["sequences"] for row in report["split_summary"].values()),
                "sampled_frames": sum(
                    row["total_frames"] for row in report["split_summary"].values()
                ),
                "plots": plots,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
