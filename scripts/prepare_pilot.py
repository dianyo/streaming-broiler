#!/usr/bin/env python3
"""Select complete train/validation tracks while retaining the full frozen taxonomy."""

import argparse
import copy
import shutil
from collections import Counter
from pathlib import Path

from poultry.common import digest, read_json, write_json
from poultry.data.store import load_manifest, save_manifest


def prepare_pilot(source, output, videos, train_tracks=12, val_tracks=4, max_frames=100000):
    source, output = Path(source), Path(output)
    if min(train_tracks, val_tracks, max_frames) < 1:
        raise ValueError("Pilot budgets must be positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Select a fresh pilot destination: {output}")
    parent = load_manifest(source)
    if "feature_contract" in parent:
        raise ValueError("Select prepared annotations before feature extraction")
    videos = set(videos)
    rows = [row for row in parent["sequences"] if row["video_stem"] in videos]
    selected_tracks = {}
    for split, budget in (("train", train_tracks), ("val", val_tracks)):
        available = sorted({row["track_key"] for row in rows if row["split"] == split})
        if not available:
            raise ValueError(f"Requested videos contain no official {split} tracks")
        selected_tracks[split] = set(available[:budget])
    selected = [
        row for row in rows
        if row["track_key"] in selected_tracks.get(row["split"], set())
    ]
    total_frames = sum(row["num_frames"] for row in selected)
    if total_frames > max_frames:
        raise ValueError(f"Pilot has {total_frames} frames, above budget {max_frames}")
    for row in selected:
        if not (Path(parent["raw_root"]) / row["video_file"]).is_file():
            raise FileNotFoundError(f"Acquire pilot video first: {row['video_file']}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "sequences").mkdir()
    shutil.copy2(source / "label_schema.json", output / "label_schema.json")
    for row in selected:
        shutil.copy2(source / row["sequence_file"], output / row["sequence_file"])
    selection = {
        "purpose": "Bounded exploratory pilot; no test sequences; not a full-dataset result",
        "parent_manifest_sha256": digest(source / "manifest.json"),
        "parent_schema_sha256": digest(source / "label_schema.json"),
        "requested_videos": sorted(videos),
        "selection_rule": "Sorted track keys, complete retained fragments, original split assignments",
        "tracks_per_split": {split: len(keys) for split, keys in selected_tracks.items()},
        "total_sampled_frames": total_frames,
        "frame_budget": max_frames,
    }
    manifest = copy.deepcopy(parent)
    manifest["sequences"] = selected
    manifest["split_definition"]["pilot_selection"] = selection
    manifest["dataset_version"] += "_pilot"
    save_manifest(output, manifest)
    filtering = read_json(source / "filtering_report.json")
    filtering["parent_filtering_report_sha256"] = digest(source / "filtering_report.json")
    filtering["raw_counts_scope"] = "Inherited parent dataset counts; pilot retained counts are separate"
    filtering["pilot_selection"] = selection
    filtering["retained_sequences"] = len(selected)
    filtering["retained_split_counts"] = dict(Counter(row["split"] for row in selected))
    write_json(output / "filtering_report.json", filtering)
    write_json(output / "PILOT_ONLY.json", selection)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--videos", required=True, nargs="+")
    parser.add_argument("--train-tracks", type=int, default=12)
    parser.add_argument("--val-tracks", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=100000)
    args = parser.parse_args()
    print(prepare_pilot(
        args.source, args.output, args.videos,
        args.train_tracks, args.val_tracks, args.max_frames,
    ))
