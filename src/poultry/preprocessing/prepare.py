"""Read the labelled release directly, preserving timestamp/bbox/target alignment."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poultry.common import IGNORE, digest, fingerprint, provenance, read_json, write_json
from poultry.data.labels import LabelPolicy, clean
from poultry.data.store import save_manifest

REQUIRED = {"frame", "track", "x1", "y1", "x2", "y2", "actions_ground", "postures_ground"}


def read_annotations(path, policy):
    tracks = defaultdict(list)
    seen = set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns {REQUIRED - set(reader.fieldnames or [])}")
        for line, row in enumerate(reader, 2):
            frame, track = int(row["frame"]), int(row["track"])
            if frame < 0 or track < 0 or (frame, track) in seen:
                raise ValueError(f"{path}:{line}: negative index or duplicate (frame, track)")
            seen.add((frame, track))
            posture = policy.canonical(row[policy.config["posture_column"]])
            action = policy.action(row[policy.config["target_column"]], posture)
            bbox = [
                float(row[k]) if clean(row[k]) else float("nan") for k in ("x1", "y1", "x2", "y2")
            ]
            tracks[track].append((frame, action, posture, bbox))
    for rows in tracks.values():
        rows.sort(key=lambda r: r[0])
    return tracks


def contiguous(rows):
    start = 0
    for i in range(1, len(rows)):
        if rows[i][0] != rows[i - 1][0] + 1:
            yield rows[start:i]
            start = i
    if rows:
        yield rows[start:]


def split_assignment(files, config, official_dir=None, groups=None):
    spec = config["split"]
    if spec["protocol"] == "official":
        if official_dir is None:
            raise ValueError(
                "Official protocol requires --official-splits pointing to upstream preprocessing/"
            )
        mapping, hashes = {}, {}
        for split in ("train", "val", "test"):
            path = Path(official_dir) / f"TAS_{split}_track_ids_v1.json"
            hashes[path.name] = digest(path)
            for track in read_json(path):
                track = int(track)
                if track in mapping:
                    raise ValueError(f"Track {track} occurs in multiple official splits")
                mapping[track] = split
        return mapping, {
            "protocol": "official",
            "unit": "released_global_track_id",
            "source_hashes": hashes,
        }
    if spec["protocol"] != "group":
        raise ValueError("split.protocol must be official or group")
    fractions = spec["fractions"]
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or not math.isclose(sum(fractions), 1):
        raise ValueError("Three positive split fractions must sum to 1")
    units = {p.stem: str(groups[p.stem]) if groups else p.stem for p in files}
    unique = sorted(set(units.values()))
    if len(unique) < 3:
        raise ValueError("At least three independent groups are needed for train/val/test")
    random.Random(spec["seed"]).shuffle(unique)
    n_train = max(1, min(len(unique) - 2, int(len(unique) * fractions[0])))
    n_val = max(1, min(len(unique) - n_train - 1, int(len(unique) * fractions[1])))
    assignments = {
        g: "train" if i < n_train else "val" if i < n_train + n_val else "test"
        for i, g in enumerate(unique)
    }
    return {stem: assignments[group] for stem, group in units.items()}, {
        "protocol": "group",
        "unit": "session" if groups else "video",
        "seed": spec["seed"],
        "groups": units,
        "assignment": assignments,
    }


def prepare(
    raw_root, output, config, label_config, official_dir=None, groups=None, require_videos=True
):
    raw_root, output = Path(raw_root).resolve(), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty prepared dataset: {output}")
    fps, sample_fps = config["native_fps"], config["sample_fps"]
    if not (0 < sample_fps <= fps) or not float(fps / sample_fps).is_integer():
        raise ValueError("sample_fps must divide native_fps exactly (e.g. 1, 5, 25 at 25 Hz)")
    stride = int(fps / sample_fps)
    files = sorted((raw_root / "annotations").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No annotation CSVs under {raw_root / 'annotations'}")
    policy = LabelPolicy(label_config)
    actions, postures, source_hashes = set(), set(), {}
    raw_counts = Counter()
    raw_tracks = 0
    for path in files:
        source_hashes[path.name] = digest(path)
        tracks = read_annotations(path, policy)
        raw_tracks += len(tracks)
        for rows in tracks.values():
            for _, action, posture, _ in rows:
                if action:
                    actions.add(action)
                    raw_counts[action] += 1
                if posture:
                    postures.add(posture)
    action_names = (
        sorted(actions) if label_config["taxonomy"] == "full" else label_config["reduced_classes"]
    )
    posture_names = sorted(postures)
    if not action_names:
        raise ValueError("No usable action labels")
    schema = {
        "actions": action_names,
        "postures": posture_names,
        "policy": label_config,
        "out_of_sight_id": action_names.index(label_config["out_of_sight"])
        if label_config["out_of_sight"] in action_names
        else None,
        "compound_labels": dict(policy.compound_counts),
        "out_of_sight_ids": [
            i
            for i, name in enumerate(action_names)
            if label_config["out_of_sight"] in name.split(",")
        ],
    }
    assignments, split_meta = split_assignment(files, config, official_dir, groups)
    output.mkdir(parents=True, exist_ok=True)
    (output / "sequences").mkdir()
    write_json(output / "label_schema.json", schema)
    dropped, rows_out = Counter(), []
    policy = LabelPolicy(label_config)
    for path in files:
        video = raw_root / "videos" / f"{path.stem}.mp4"
        if require_videos and not video.is_file():
            raise FileNotFoundError(f"Annotation has no matching video: {video}")
        tokens = path.stem.split("_")
        if len(tokens) != 7:
            raise ValueError(f"Expected the official seven-token filename: {path.name}")
        video_id, setup, age = map(int, tokens[:3])
        if (
            config["split"]["protocol"] == "official"
            and setup == 1
            and age <= config["split"].get("exclude_setup1_age_le", -1)
        ):
            dropped["official_excluded_video"] += 1
            continue
        for track, track_rows in read_annotations(path, policy).items():
            split = assignments.get(
                track if config["split"]["protocol"] == "official" else path.stem
            )
            if split is None:
                dropped["unassigned_track"] += 1
                continue
            for segment, run in enumerate(contiguous(track_rows)):
                if len(run) / fps < config["min_sequence_seconds"]:
                    dropped["short_run_frames"] += len(run)
                    continue
                sampled = run[::stride]
                frame_indices = np.array([r[0] for r in sampled], dtype=np.int64)
                if np.any(frame_indices < config["frame_index_base"]):
                    raise ValueError("frame_index_base exceeds an annotation frame index")
                bboxes = np.array([r[3] for r in sampled], dtype=np.float32)
                area = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
                valid = (
                    np.isfinite(bboxes).all(1)
                    & (bboxes >= 0).all(1)
                    & (bboxes <= 1).all(1)
                    & (bboxes[:, 2] > bboxes[:, 0])
                    & (bboxes[:, 3] > bboxes[:, 1])
                    & (area >= config["min_crop_area"])
                )
                labels = np.array(
                    [policy.encode(r[1], action_names) for r in sampled], dtype=np.int64
                )
                posture_labels = np.array(
                    [policy.encode(r[2], posture_names) for r in sampled], dtype=np.int64
                )
                invalid = ~valid
                dropped["invalid_crop_frames"] += int(invalid.sum())
                dropped["truncated_crop_frames"] += int(
                    ((bboxes <= 0).any(1) | (bboxes >= 1).any(1)).sum()
                )
                if config["invalid_crop_policy"] == "mask_visible_labels":
                    mask = invalid & ~np.isin(labels, schema["out_of_sight_ids"])
                    labels[mask] = IGNORE
                    posture_labels[invalid] = IGNORE
                elif config["invalid_crop_policy"] != "keep":
                    raise ValueError("invalid_crop_policy must be mask_visible_labels or keep")
                if np.all(labels == IGNORE):
                    dropped["unlabelled_run"] += 1
                    continue
                seq_id = f"{path.stem}__{track:04d}__{segment:04d}"
                relative = f"sequences/{seq_id}.npz"
                np.savez_compressed(
                    output / relative,
                    labels=labels,
                    posture_labels=posture_labels,
                    frame_indices=frame_indices,
                    timestamps=(frame_indices - config["frame_index_base"]) / fps,
                    bboxes=bboxes,
                    crop_valid=valid,
                    raw_actions=np.array([r[1] for r in sampled]),
                    raw_postures=np.array([r[2] for r in sampled]),
                )
                rows_out.append(
                    {
                        "sequence_id": seq_id,
                        "video_stem": path.stem,
                        "video_id": video_id,
                        "setup_id": setup,
                        "age": age,
                        "track_id": track,
                        "track_key": f"{path.stem}:{track}",
                        "split": split,
                        "sequence_file": relative,
                        "sequence_sha256": digest(output / relative),
                        "video_file": str(video.relative_to(raw_root)),
                        "num_frames": len(sampled),
                        "native_start_frame": int(frame_indices[0]),
                        "native_end_frame": int(frame_indices[-1]),
                    }
                )
    if not rows_out:
        raise ValueError(
            "Filtering produced no usable sequences; inspect filtering_report.json/config"
        )
    manifest = {
        "format_version": 1,
        "dataset_version": config["dataset_version"],
        "raw_root": str(raw_root),
        "data_config": config,
        "native_fps": fps,
        "sample_fps": sample_fps,
        "sequences": rows_out,
        "annotation_hashes": source_hashes,
        "split_definition": split_meta,
        "source_fingerprint": fingerprint(source_hashes),
        "provenance": provenance(config),
    }
    save_manifest(output, manifest)
    write_json(
        output / "filtering_report.json",
        {
            "raw_video_count": len(files),
            "raw_track_count": raw_tracks,
            "raw_action_frame_counts": dict(raw_counts),
            "events": dict(dropped),
            "retained_sequences": len(rows_out),
            "retained_split_counts": dict(Counter(r["split"] for r in rows_out)),
            "rules": config,
            "annotation_gaps": "Split into contiguous native-frame runs; no interpolation or frame concatenation.",
        },
    )
    return manifest
