#!/usr/bin/env python3
"""Select bounded posthoc error windows and inspect their actual decoded video evidence."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from poultry.common import IGNORE, digest, fingerprint, provenance, read_json, valid_runs, write_json
from poultry.data.labels import out_of_sight_ids
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.evaluation.metrics import segments
from poultry.feature_extraction.encoders import crop_rgb

FAMILIES = ("frame", "tcn", "transformer", "mamba2", "gated_delta")
CATEGORIES = {
    "occlusion": "Error within 2 seconds before or 8 seconds after a labelled Out_of_sight interval with visible reappearance.",
    "short_transition": "Error near a labelled transition involving a behavior segment lasting at most 2 seconds.",
    "long_behavior": "Error within one uninterrupted labelled behavior lasting at least 30 seconds.",
    "rare_behavior": "Error on a categorical action with fewer than 1,000 supervised TRAIN observations.",
    "inactive_resting": "Observed Inactive/Resting categorical confusion; visual similarity requires manual verification.",
    "invalid_partial_crop": "Invalid crop or box touching the image edge, with nearby labelled errors; truncation/visibility cause requires manual verification.",
    "out_of_sight": "Incorrect prediction during a labelled Out_of_sight interval.",
    "crowded_background": "High cross-model disagreement error window for manual crowding assessment; crowding is not automatically established.",
    "label_ambiguity": "A strict majority of compared models share the same wrong prediction; annotation error is not automatically established.",
}
MANUAL = {"inactive_resting", "invalid_partial_crop", "crowded_background", "label_ambiguity"}


def safe_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe artifact path: {relative}")
    return Path(root) / relative


def collect(root, features, comparisons=None, split="test"):
    """Load aligned predictions for either the frozen main run or explicit variants.

    The legacy path remains deliberately strict: it accepts only the five verified
    main-test evaluations from a frozen research run.  Explicit comparisons are
    intended for validation-set architecture/interval investigations and provide
    their evaluation/checkpoint paths directly.
    """
    if split not in {"val", "test"}:
        raise ValueError("Qualitative review split must be val or test")
    root = Path(root).resolve() if root is not None else None
    features = Path(features).resolve()
    manifest = load_manifest(features)
    schema = read_json(features / "label_schema.json")
    contract_hash = verify_feature_contract(features, manifest)
    fixture = manifest["dataset_version"].startswith("SYNTHETIC_")
    if manifest["split_definition"]["protocol"] != "official" and not fixture:
        raise ValueError("Primary error review requires the frozen official split")
    research_hash = None
    if comparisons is None and root is not None and (root / "research_manifest.json").exists():
        from poultry.experiments import _validate_contract, verified_tasks
        plan = read_json(root / "research_manifest.json")
        _validate_contract(plan, verify_content=True)
        if plan["contract"]["feature_contract_hash"] != contract_hash:
            raise ValueError("Research run and review feature contracts differ")
        verified = verified_tasks(plan, root)
        main = [t for t in plan["tasks"] if t["kind"] == "evaluate" and t["stage"] == "main_test"]
        if len(main) < 15 or any(t["id"] not in verified for t in main):
            raise ValueError("Complete all frozen main-test seeds before posthoc error review")
        research_hash = plan["contract_hash"]
    elif comparisons is None and not fixture:
        raise ValueError("Real error review requires a frozen research manifest and verified evaluations")
    counts = np.zeros(len(schema["actions"]), dtype=np.int64)
    for row in manifest["sequences"]:
        if row["split"] == "train":
            if digest(safe_path(features, row["sequence_file"])) != row["sequence_sha256"]:
                raise ValueError("Corrupt training labels during rarity accounting")
            labels = load_sequence(features, row)["labels"]
            counts += np.bincount(labels[labels != IGNORE], minlength=len(counts))
    source_rows = {r["sequence_id"]: r for r in manifest["sequences"] if r["split"] == split}
    if not source_rows:
        raise ValueError(f"No {split} sequences available for review")
    evaluations, prediction_rows, source_files = {}, {}, {}
    split_hash = fingerprint(manifest["split_definition"])
    if comparisons is None:
        if root is None:
            raise ValueError("Legacy review requires --root")
        if split != "test":
            raise ValueError("Legacy frozen-run review is test-only")
        entries = [
            {
                "name": family,
                "family": family,
                "seed": 0,
                "evaluation": root / "main" / family / "seed0" / "stream" / "evaluation",
                "checkpoint": root / "main" / family / "seed0" / "fit" / "best.pt",
            }
            for family in FAMILIES
        ]
    else:
        entries = list(comparisons)
        if not 2 <= len(entries) <= 12:
            raise ValueError("Explicit qualitative comparisons require 2-12 model variants")
    model_order = []
    for entry in entries:
        name = str(entry.get("name", "")).strip()
        if not name or name in evaluations:
            raise ValueError("Comparison model names must be nonempty and unique")
        path = Path(entry["evaluation"]).resolve()
        checkpoint = Path(entry["checkpoint"]).resolve()
        value = read_json(path / "evaluation.json")
        if (value["split"] != split or value["feature_contract_hash"] != contract_hash
                or value["split_hash"] != split_hash or value["label_schema"] != schema
                or value["protocol"].get("mode") != "stream"
                or value.get("oracle_occlusion_reset_seconds") is not None):
            raise ValueError("Compared predictions changed split/features/schema/stream protocol")
        if entry.get("seed") is not None and value["training_config"]["seed"] != entry["seed"]:
            raise ValueError(f"Comparison seed mismatch: {name}")
        if entry.get("family") is not None and value["model"]["family"] != entry["family"]:
            raise ValueError(f"Comparison family mismatch: {name}")
        ids = [r["sequence_id"] for r in value["sequences"]]
        if len(ids) != len(set(ids)) or set(ids) != set(source_rows):
            raise ValueError(f"Comparison omitted or duplicated {split} sequences: {name}")
        saved_counts = value.get("training_frame_counts")
        if saved_counts is not None and not np.array_equal(saved_counts, counts):
            raise ValueError("Model training counts differ from verified TRAIN label counts")
        evaluations[name] = path
        prediction_rows[name] = {r["sequence_id"]: r for r in value["sequences"]}
        source_files[str(path / "evaluation.json")] = digest(path / "evaluation.json")
        source_files[str(checkpoint)] = digest(checkpoint)
        model_order.append(name)
    sequences = {}
    for sid, row in sorted(source_rows.items()):
        if digest(safe_path(features, row["sequence_file"])) != row["sequence_sha256"]:
            raise ValueError(f"Corrupt source {split} annotations: {sid}")
        original = load_sequence(features, row)
        predicted, probabilities, prediction_sources = [], [], {}
        for name in model_order:
            prediction_row = prediction_rows[name][sid]
            if any(prediction_row.get(key) != row[key] for key in row):
                raise ValueError("Prediction row changed source annotation metadata")
            path = safe_path(evaluations[name], prediction_row["prediction_file"])
            with np.load(path, allow_pickle=False) as file:
                arrays = {key: file[key] for key in file.files}
            for key in ("labels", "frame_indices", "timestamps", "crop_valid"):
                if not np.array_equal(arrays[key], original[key]):
                    raise ValueError(f"Cross-model/source frame alignment differs: {name}/{sid}/{key}")
            p, probability = arrays["predicted"], arrays["probabilities"]
            if (len(p) != row["num_frames"] or probability.shape != (len(p), len(counts))
                    or not np.isfinite(probability).all()
                    or not np.allclose(probability.sum(-1), 1, atol=1e-4)
                    or not np.array_equal(p, probability.argmax(-1))):
                raise ValueError(f"Invalid saved predictions: {name}/{sid}")
            predicted.append(p)
            probabilities.append(probability)
            prediction_sources[str(path)] = digest(path)
        sequences[sid] = {"row": row, "arrays": original, "predicted": np.stack(predicted),
                          "probabilities": np.stack(probabilities),
                          "prediction_sources_sha256": prediction_sources}
    return {"root": root, "features": features, "manifest": manifest, "schema": schema,
            "feature_contract_hash": contract_hash, "split_hash": split_hash,
            "research_contract_hash": research_hash, "train_counts": counts,
            "sequences": sequences, "source_files_sha256": source_files, "fixture": fixture,
            "model_order": model_order, "split": split}


def window(anchor, length, fps, seconds):
    width = min(length, max(1, round(fps * seconds)))
    start = max(0, min(length - width, anchor - width // 2))
    return start, start + width


def select_cases(data, per_category=2, window_seconds=12, rare_threshold=1000,
                 max_cases=None):
    if not 1 <= per_category <= 6 or not 0 < window_seconds <= 60 or rare_threshold < 1:
        raise ValueError("Review selection must be bounded: 1–6 cases/category, <=60 seconds/window")
    if max_cases is not None and not 1 <= max_cases <= len(CATEGORIES) * per_category:
        raise ValueError(
            f"--max-cases must be between 1 and {len(CATEGORIES) * per_category}"
        )
    candidates = defaultdict(list)
    fps = data["manifest"]["sample_fps"]
    oos = out_of_sight_ids(data["schema"])
    names = data["schema"]["actions"]
    pair = {i for i, name in enumerate(names) if name.lower() in {"inactive", "resting"}}
    rare = np.flatnonzero(data["train_counts"] < rare_threshold)
    for sid, sequence in data["sequences"].items():
        arrays, p = sequence["arrays"], sequence["predicted"]
        y, valid = arrays["labels"], arrays["labels"] != IGNORE
        error_models = ((p != y[None]) & valid[None]).sum(0)
        disagreement = np.array([len(set(p[:, i])) - 1 for i in range(len(y))])
        runs = segments(y, (IGNORE,))

        def candidate(category, indices, observed):
            indices = np.asarray(list(indices), dtype=int)
            if len(indices) == 0 or not np.any(error_models[indices]):
                return
            weights = error_models[indices] * 10 + disagreement[indices]
            anchor = int(indices[int(np.argmax(weights))])
            focus = observed.get("geometry_index", observed.get("boundary_index"))
            if category == "occlusion":
                focus = observed["occlusion_stop"]
            center = anchor if focus is None else (anchor + int(focus)) // 2
            start, stop = window(center, len(y), fps, window_seconds)
            supervised = int(valid[start:stop].sum())
            candidates[category].append({"sequence_id": sid, "anchor_index": anchor,
                "start_index": start, "stop_index": stop, "observed": observed,
                "window_errors": int(error_models[start:stop].sum()),
                "window_supervised_frames": supervised,
                "window_error_fraction": float(
                    error_models[start:stop].sum() / max(len(data["model_order"]) * supervised, 1)
                ),
                "anchor_models_in_error": int(error_models[anchor]),
                "anchor_distinct_predictions": int(disagreement[anchor] + 1)})

        for start, stop in valid_runs(np.isin(y, oos)):
            reappearance = stop < len(y) and y[stop] != IGNORE and y[stop] not in oos
            if reappearance:
                candidate("occlusion", range(max(0, start - round(2 * fps)),
                                               min(len(y), stop + round(8 * fps))),
                          {"occlusion_start": start, "occlusion_stop": stop,
                           "occlusion_seconds": (stop - start) / fps, "visible_reappearance": True})
            candidate("out_of_sight", range(start, stop),
                      {"occlusion_start": start, "occlusion_stop": stop,
                       "occlusion_seconds": (stop - start) / fps})
        for label, start, stop in runs:
            duration = (stop - start) / fps
            if duration >= 30:
                candidate("long_behavior", range(start, stop),
                          {"action": names[label], "segment_start": start, "segment_stop": stop,
                           "segment_seconds": duration})
            if duration <= 2:
                transitions = [i for i in (start, stop) if 0 < i < len(y)
                               and y[i - 1] != IGNORE and y[i] != IGNORE and y[i - 1] != y[i]]
                for boundary in transitions:
                    candidate("short_transition", range(max(0, boundary - round(fps)),
                                                          min(len(y), boundary + round(fps) + 1)),
                              {"boundary_index": boundary, "short_segment_start": start,
                               "short_segment_stop": stop, "short_segment_seconds": duration})
        candidate("rare_behavior", np.flatnonzero(np.isin(y, rare)),
                  {"rarity_source": "TRAIN labels only", "threshold_train_frames": rare_threshold})
        if len(pair) == 2:
            confusion = np.isin(y, list(pair)) & ((np.isin(p, list(pair)) & (p != y[None])).any(0))
            candidate("inactive_resting", np.flatnonzero(confusion),
                      {"label_pair": [names[i] for i in sorted(pair)], "visual_similarity_confirmed": False})
        boxes = arrays["bboxes"]
        touching = ((boxes[:, :2] <= 0.01).any(1) | (boxes[:, 2:] >= .99).any(1))
        geometry = ~arrays["crop_valid"].astype(bool) | touching
        for index in np.flatnonzero(geometry):
            candidate("invalid_partial_crop", range(max(0, index - round(2 * fps)),
                                                       min(len(y), index + round(2 * fps) + 1)),
                      {"geometry_index": int(index), "crop_valid": bool(arrays["crop_valid"][index]),
                       "box_touches_frame_edge": bool(touching[index]), "truncation_confirmed": False})
        candidate("crowded_background", np.flatnonzero((error_models > 0) & (disagreement > 0)),
                  {"selection_proxy": "cross-model prediction disagreement", "crowding_confirmed": False})
        majority = len(data["model_order"]) // 2 + 1
        consensus_wrong = np.array([
            max(np.bincount(p[:, i], minlength=len(names))) >= majority
            and error_models[i] >= majority
            for i in range(len(y))
        ])
        candidate("label_ambiguity", np.flatnonzero(consensus_wrong),
                  {"selection_proxy": f"at least {majority} compared models share an incorrect prediction",
                   "label_ambiguity_confirmed": False})
    categories, cases, by_window = {}, [], {}
    for category, criterion in CATEGORIES.items():
        # At most one candidate per sequence in a category; ties are lexical, never random.
        ranked = sorted(candidates[category], key=lambda c: (-c["window_error_fraction"],
                       -c["window_errors"], c["sequence_id"], c["anchor_index"]))
        chosen, seen = [], set()
        for candidate in ranked:
            if candidate["sequence_id"] in seen:
                continue
            seen.add(candidate["sequence_id"])
            chosen.append(candidate)
            if len(chosen) == per_category:
                break
        ids = []
        for candidate in chosen:
            key = (candidate["sequence_id"], candidate["start_index"], candidate["stop_index"])
            if key not in by_window:
                label = int(data["sequences"][candidate["sequence_id"]]["arrays"]["labels"][
                    candidate["anchor_index"]
                ])
                case = {"case_id": f"case_{len(cases) + 1:02d}", **copy.deepcopy(candidate),
                        "target": label,
                        "target_name": names[label] if label != IGNORE else "MASKED",
                        "categories": [], "category_evidence": {},
                        "manual_review_status": "pending"}
                cases.append(case)
                by_window[key] = case
            case = by_window[key]
            case["categories"].append(category)
            case["category_evidence"][category] = {**candidate["observed"],
                                                    "error_anchor_index": candidate["anchor_index"]}
            ids.append(case["case_id"])
        categories[category] = {"status": "selected" if ids else "no_case", "criterion": criterion,
            "manual_causal_verification_needed": category in MANUAL,
            "eligible_sequences": len({c["sequence_id"] for c in ranked}), "case_ids": ids,
            "reason_if_empty": None if ids else "No labelled qualifying error window under the fixed criteria; no example fabricated."}
    if max_cases is not None and len(cases) > max_cases:
        # Greedily retain category coverage first, then target-class diversity and
        # error strength.  All tie breaking remains deterministic.
        remaining = list(cases)
        chosen = []
        covered_categories = set()
        covered_targets = set()
        while remaining and len(chosen) < max_cases:
            remaining.sort(
                key=lambda case: (
                    -len(set(case["categories"]) - covered_categories),
                    -(case["target_name"] not in covered_targets),
                    -len(case["categories"]),
                    -case["window_error_fraction"],
                    -case["window_errors"],
                    case["case_id"],
                )
            )
            case = remaining.pop(0)
            chosen.append(case)
            covered_categories.update(case["categories"])
            covered_targets.add(case["target_name"])
        id_map = {
            case["case_id"]: f"case_{index:02d}"
            for index, case in enumerate(chosen, 1)
        }
        for category in categories.values():
            previous = category["case_ids"]
            category["case_ids"] = [id_map[case_id] for case_id in previous if case_id in id_map]
            if previous and not category["case_ids"]:
                category["status"] = "not_selected_due_to_case_limit"
                category["reason_if_empty"] = (
                    f"Eligible cases existed but were omitted by the {max_cases}-case diversity cap."
                )
        for case in chosen:
            case["case_id"] = id_map[case["case_id"]]
        cases = chosen
    return cases, categories


def sample_indices(start, stop, anchor, maximum=6, required=()):
    # Event/geometry witnesses take priority over evenly spaced scenery frames.
    chosen = []
    priorities = [*required, anchor, start, stop - 1,
                  *np.linspace(start, stop - 1, min(maximum, stop - start), dtype=int).tolist()]
    for index in priorities:
        index = int(index)
        if start <= index < stop and index not in chosen:
            chosen.append(index)
        if len(chosen) >= min(maximum, stop - start):
            break
    return sorted(chosen)


def decode_frames(path, native_indices, native_fps):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - native_fps) > .01:
            raise ValueError(f"Cannot decode expected native FPS: {path}")
        frames = {}
        for index in sorted(set(native_indices)):
            if index < 0:
                raise ValueError("Negative native frame index")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, bgr = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index - 1) > .25:
                raise ValueError(f"Decoded frame alignment failed: {path}:{index}")
            frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return frames
    finally:
        cap.release()


def make_contact_sheets(sequence, indices, frames, schema, frame_base, directory):
    from PIL import Image, ImageDraw
    tile_w, tile_h = 480, 350
    columns = 3
    height = tile_h * ((len(indices) + columns - 1) // columns)
    crops = Image.new("RGB", (tile_w * columns, height), "#edf1f4")
    context = Image.new("RGB", crops.size, "#edf1f4")
    descriptors = []
    frame_directory = directory / "frames"
    crop_directory = directory / "crops"
    frame_directory.mkdir()
    crop_directory.mkdir()
    arrays = sequence["arrays"]
    for panel, index in enumerate(indices):
        native = int(arrays["frame_indices"][index]) - frame_base
        frame = frames[native]
        bbox = arrays["bboxes"][index]
        valid = bool(arrays["crop_valid"][index])
        label = int(arrays["labels"][index])
        action = "MASKED: no supervised label" if label == IGNORE else schema["actions"][label]
        x, y = (panel % columns) * tile_w, (panel // columns) * tile_h
        preview = None
        finite_bbox = bool(np.isfinite(bbox).all())
        if finite_bbox:
            try:
                preview = crop_rgb(frame, bbox, sequence["crop_margin"])
            except (ValueError, OverflowError):
                pass
        raw = Image.fromarray(frame)
        frame_name = f"frame_{panel + 1:02d}_sample_{index:06d}.png"
        raw_path = frame_directory / frame_name
        raw.save(raw_path)
        annotated = raw.copy()
        raw_draw = ImageDraw.Draw(annotated)
        h, w = frame.shape[:2]
        bounds = [max(0, min(w - 1, float(bbox[0]) * w)),
                  max(0, min(h - 1, float(bbox[1]) * h)),
                  max(0, min(w - 1, float(bbox[2]) * w)),
                  max(0, min(h - 1, float(bbox[3]) * h))]
        if finite_bbox and bounds[2] > bounds[0] and bounds[3] > bounds[1]:
            raw_draw.rectangle(bounds, outline="#ff2438", width=max(2, w // 350))
        annotated_name = f"frame_{panel + 1:02d}_sample_{index:06d}_bbox.png"
        annotated_path = frame_directory / annotated_name
        annotated.save(annotated_path)
        annotated.thumbnail((tile_w - 12, 260))
        context.paste(annotated, (x + (tile_w - annotated.width) // 2, y + 6))
        crop = Image.fromarray(preview) if preview is not None else Image.new("RGB", (224, 224), "#cccccc")
        crop_path = None
        if preview is not None:
            crop_name = f"crop_{panel + 1:02d}_sample_{index:06d}.png"
            crop_path = crop_directory / crop_name
            crop.save(crop_path)
        crop.thumbnail((tile_w - 12, 260))
        crops.paste(crop, (x + (tile_w - crop.width) // 2, y + 6))
        text = [f"sample {index}; annotation frame {int(arrays['frame_indices'][index])}; native {native}",
                f"time {float(arrays['timestamps'][index]):.3f}s; target {action}"[:77],
                "raw margin crop; encoder input valid" if valid else "VISUAL PREVIEW ONLY: encoder input was ZERO/MASKED"]
        for sheet in (crops, context):
            draw = ImageDraw.Draw(sheet)
            for line, content in enumerate(text):
                draw.text((x + 6, y + 268 + line * 20), content,
                          fill="#142334" if valid else "#8a1728")
        descriptors.append({"sample_index": int(index), "annotation_frame_index": int(arrays["frame_indices"][index]),
            "native_frame_index": native, "timestamp": float(arrays["timestamps"][index]),
            "crop_valid": valid, "target": label, "target_name": action,
            "bbox": [float(v) if np.isfinite(v) else None for v in bbox],
            "bbox_finite": finite_bbox, "decoded_rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
            "raw_margin_crop_sha256": hashlib.sha256(preview.tobytes()).hexdigest() if preview is not None else None,
            "encoder_input_was_zero": not valid,
            "raw_frame": str(raw_path.relative_to(directory)),
            "annotated_frame": str(annotated_path.relative_to(directory)),
            "crop_preview": str(crop_path.relative_to(directory)) if crop_path is not None else None})
    crops.save(directory / "crop_contact_sheet.png")
    context.save(directory / "full_frame_context.png")
    return descriptors


def write_sampled_frames(directory, descriptors):
    fields = (
        "sample_index", "annotation_frame_index", "native_frame_index", "timestamp",
        "crop_valid", "target", "target_name", "bbox_x1", "bbox_y1", "bbox_x2",
        "bbox_y2", "bbox_finite", "encoder_input_was_zero", "raw_frame",
        "annotated_frame", "crop_preview", "decoded_rgb_sha256",
        "raw_margin_crop_sha256",
    )
    with (directory / "sampled_frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for descriptor in descriptors:
            bbox = descriptor["bbox"]
            row = {key: descriptor.get(key, "") for key in fields}
            row.update({
                "bbox_x1": bbox[0], "bbox_y1": bbox[1],
                "bbox_x2": bbox[2], "bbox_y2": bbox[3],
            })
            writer.writerow(row)


def write_timeline_table(sequence, start, stop, schema, model_order, output):
    arrays = sequence["arrays"]
    fields = [
        "window_offset", "sample_index", "annotation_frame_index", "timestamp",
        "crop_valid", "target_id", "target_name", "bbox_x1", "bbox_y1",
        "bbox_x2", "bbox_y2",
    ]
    for name in model_order:
        fields.extend((
            f"{name}_prediction_id", f"{name}_prediction_name",
            f"{name}_correct", f"{name}_confidence", f"{name}_target_probability",
        ))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for offset, index in enumerate(range(start, stop)):
            target = int(arrays["labels"][index])
            bbox = arrays["bboxes"][index]
            row = {
                "window_offset": offset,
                "sample_index": index,
                "annotation_frame_index": int(arrays["frame_indices"][index]),
                "timestamp": float(arrays["timestamps"][index]),
                "crop_valid": bool(arrays["crop_valid"][index]),
                "target_id": target,
                "target_name": schema["actions"][target] if target != IGNORE else "MASKED",
                "bbox_x1": float(bbox[0]) if np.isfinite(bbox[0]) else "",
                "bbox_y1": float(bbox[1]) if np.isfinite(bbox[1]) else "",
                "bbox_x2": float(bbox[2]) if np.isfinite(bbox[2]) else "",
                "bbox_y2": float(bbox[3]) if np.isfinite(bbox[3]) else "",
            }
            for model_index, name in enumerate(model_order):
                prediction = int(sequence["predicted"][model_index, index])
                probability = sequence["probabilities"][model_index, index]
                row.update({
                    f"{name}_prediction_id": prediction,
                    f"{name}_prediction_name": schema["actions"][prediction],
                    f"{name}_correct": "" if target == IGNORE else prediction == target,
                    f"{name}_confidence": float(probability[prediction]),
                    f"{name}_target_probability": "" if target == IGNORE else float(probability[target]),
                })
            writer.writerow(row)


def write_label_palette(output, schema):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import to_hex
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("turbo", len(schema["actions"]))
    with (output / "label_palette.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("label_id", "label_name", "hex_color", "masked_hatch"),
            lineterminator="\n",
        )
        writer.writeheader()
        for label, name in enumerate(schema["actions"]):
            writer.writerow({
                "label_id": label, "label_name": name,
                "hex_color": to_hex(cmap(label)), "masked_hatch": "",
            })
        writer.writerow({
            "label_id": IGNORE, "label_name": "MASKED", "hex_color": "#bcbfc5",
            "masked_hatch": "//",
        })


def write_ingredient_readme(output):
    (output / "README.md").write_text(
        "# Qualitative error-review ingredients\n\n"
        "Each `cases/case_XX` directory is independently reconstructable.\n\n"
        "- `evidence_sheet.png`: combined review image (kept for convenient browsing).\n"
        "- `full_frame_context.png`, `crop_contact_sheet.png`, `aligned_timeline.png`: "
        "separate figure panels.\n"
        "- `frames/*.png`: lossless decoded screenshots, both clean and bounding-box annotated.\n"
        "- `crops/*.png`: individual margin crops when a finite crop could be rendered.\n"
        "- `sampled_frames.csv`: screenshot indices, timestamps, boxes, labels, validity, and paths.\n"
        "- `timeline.csv`: one row per timestep with ground truth and every model prediction.\n"
        "- `aligned_predictions.npz`: lossless arrays including all class probabilities.\n"
        "- `case.json`: complete case-level selection and file metadata.\n\n"
        "`label_palette.csv` records the exact colors used by the generated timeline. "
        "All cases are deterministic posthoc candidates and remain pending manual interpretation.\n"
    )


def timeline(sequence, start, stop, schema, output, title, model_order=FAMILIES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    arrays, p = sequence["arrays"], sequence["predicted"]
    y, names = arrays["labels"][start:stop], schema["actions"]
    values = np.vstack([y, p[:, start:stop]])
    cmap = plt.get_cmap("turbo", len(names)).copy()
    cmap.set_bad("#bcbfc5")
    fig, ax = plt.subplots(figsize=(14.4, 4.8))
    ax.imshow(np.ma.masked_equal(values, IGNORE), aspect="auto", interpolation="nearest",
              cmap=cmap, vmin=-.5, vmax=len(names) - .5)
    for i in np.flatnonzero(y == IGNORE):
        ax.axvspan(i - .5, i + .5, color="#cccccc", alpha=.35, hatch="//", linewidth=0)
    for model in range(len(model_order)):
        error = (p[model, start:stop] != y) & (y != IGNORE)
        ax.scatter(np.flatnonzero(error), np.full(error.sum(), model + 1),
                   marker=".", color="black", s=9)
    ticks = np.unique(np.linspace(0, stop - start - 1, min(7, stop - start), dtype=int))
    ax.set_xticks(ticks, [f"{arrays['timestamps'][start + i]:.2f}" for i in ticks])
    ax.set_yticks(range(len(model_order) + 1), ["Ground truth", *model_order])
    ax.set_xlabel("Annotation timestamp (s); black dots indicate labelled prediction errors; hatched spans are masked")
    ax.set_title(title)
    present = sorted(set(values.ravel()) - {IGNORE})
    ax.legend(handles=[Patch(color=cmap(label), label=names[label]) for label in present],
              loc="upper center", bbox_to_anchor=(.5, -.18), ncol=min(4, len(present)), fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_case_catalog(output, cases):
    fields = (
        "case_id", "target_name", "categories", "sequence_id", "anchor_index",
        "start_index", "stop_index", "window_error_fraction", "window_errors",
        "anchor_models_in_error", "evidence_sheet", "aligned_timeline", "ingredients",
    )
    rows = []
    for case in cases:
        rows.append({
            "case_id": case["case_id"],
            "target_name": case["target_name"],
            "categories": "|".join(case["categories"]),
            "sequence_id": case["sequence_id"],
            "anchor_index": case["anchor_index"],
            "start_index": case["start_index"],
            "stop_index": case["stop_index"],
            "window_error_fraction": case["window_error_fraction"],
            "window_errors": case["window_errors"],
            "anchor_models_in_error": case["anchor_models_in_error"],
            "evidence_sheet": case["images"]["evidence_sheet"],
            "aligned_timeline": case["images"]["aligned_timeline"],
            "ingredients": case["case_metadata"],
        })
    with (output / "case_catalog.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Qualitative error-review candidates",
        "",
        "These deterministic posthoc cases are candidates for manual inspection, not an independent performance estimate.",
        "",
        "| Case | Target | Categories | Sequence | Evidence | Ingredients |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['case_id']} | {row['target_name']} | {row['categories']} | "
            f"`{row['sequence_id']}` | [sheet]({row['evidence_sheet']}) | "
            f"[case JSON]({row['ingredients']}) |"
        )
    (output / "case_catalog.md").write_text("\n".join(lines) + "\n")


def review(root, features, raw_root, output, per_category=2, window_seconds=12,
           comparisons=None, split="test", max_cases=None):
    from PIL import Image, ImageDraw
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh review output to preserve existing inspection artifacts")
    data = collect(root, features, comparisons=comparisons, split=split)
    cases, categories = select_cases(
        data, per_category, window_seconds, max_cases=max_cases
    )
    raw_root = Path(raw_root).resolve()
    by_video = defaultdict(set)
    selected = {}
    frame_base = data["manifest"]["data_config"]["frame_index_base"]
    for case in cases:
        sequence = data["sequences"][case["sequence_id"]]
        witnesses = []
        for observed in case["category_evidence"].values():
            for key in ("geometry_index", "boundary_index", "occlusion_start", "occlusion_stop"):
                if key in observed:
                    witnesses.append(observed[key])
        witnesses.extend(observed["error_anchor_index"] for observed in case["category_evidence"].values())
        indices = sample_indices(case["start_index"], case["stop_index"], case["anchor_index"],
                                 required=witnesses)
        selected[case["case_id"]] = indices
        by_video[sequence["row"]["video_file"]].update(int(sequence["arrays"]["frame_indices"][i]) - frame_base
                                                      for i in indices)
    decoded, video_hashes = {}, {}
    for relative, indices in sorted(by_video.items()):
        path = safe_path(raw_root, relative)
        video_hashes[str(path)] = digest(path)
        decoded[relative] = decode_frames(path, indices, data["manifest"]["native_fps"])
    output.mkdir(parents=True)
    for case in cases:
        sequence = data["sequences"][case["sequence_id"]]
        sequence["crop_margin"] = data["manifest"]["data_config"]["crop_margin"]
        directory = output / "cases" / case["case_id"]
        directory.mkdir(parents=True)
        start, stop = case["start_index"], case["stop_index"]
        case["video_stem"] = sequence["row"]["video_stem"]
        case["video_file"] = sequence["row"]["video_file"]
        case["sequence_annotation_sha256"] = sequence["row"]["sequence_sha256"]
        case["prediction_sources_sha256"] = sequence["prediction_sources_sha256"]
        case["frames"] = make_contact_sheets(sequence, selected[case["case_id"]],
            decoded[case["video_file"]], data["schema"], frame_base, directory)
        write_sampled_frames(directory, case["frames"])
        timeline(sequence, start, stop, data["schema"], directory / "aligned_timeline.png",
                 f"{case['case_id']} / {case['sequence_id']} / {', '.join(case['categories'])}",
                 data["model_order"])
        write_timeline_table(
            sequence, start, stop, data["schema"], data["model_order"],
            directory / "timeline.csv",
        )
        arrays = sequence["arrays"]
        np.savez_compressed(directory / "aligned_predictions.npz", labels=arrays["labels"][start:stop],
            predicted=sequence["predicted"][:, start:stop], probabilities=sequence["probabilities"][:, start:stop],
            frame_indices=arrays["frame_indices"][start:stop], timestamps=arrays["timestamps"][start:stop],
            crop_valid=arrays["crop_valid"][start:stop], bboxes=arrays["bboxes"][start:stop],
            family_order=np.asarray(data["model_order"]), model_order=np.asarray(data["model_order"]))
        images = [Image.open(directory / name).convert("RGB") for name in
                  ("full_frame_context.png", "crop_contact_sheet.png", "aligned_timeline.png")]
        width = max(im.width for im in images)
        resized = [im.resize((width, round(im.height * width / im.width))) for im in images]
        sheet = Image.new("RGB", (width, sum(im.height for im in resized) + 45), "white")
        ImageDraw.Draw(sheet).text((10, 10),
            f"POSTHOC QUALITATIVE REVIEW / manual verification pending / {split} split / "
            f"{len(data['model_order'])} variants", fill="black")
        top = 45
        for image in resized:
            sheet.paste(image, (0, top)); top += image.height
        sheet.save(directory / "evidence_sheet.png")
        case["images"] = {name: str((directory / (name + ".png")).relative_to(output)) for name in
                          ("crop_contact_sheet", "full_frame_context", "aligned_timeline", "evidence_sheet")}
        case["aligned_predictions"] = str((directory / "aligned_predictions.npz").relative_to(output))
        case["tables"] = {
            "sampled_frames": str((directory / "sampled_frames.csv").relative_to(output)),
            "timeline": str((directory / "timeline.csv").relative_to(output)),
        }
        case["case_metadata"] = str((directory / "case.json").relative_to(output))
        case["manual_verification_needed"] = [cat for cat in case["categories"] if cat in MANUAL]
        write_json(directory / "case.json", case)
    write_label_palette(output, data["schema"])
    write_ingredient_readme(output)
    write_case_catalog(output, cases)
    source_files = {**data["source_files_sha256"], **video_hashes,
        str(data["features"] / "manifest.json"): digest(data["features"] / "manifest.json"),
        str(data["features"] / "label_schema.json"): digest(data["features"] / "label_schema.json")}
    result = {
        "format_version": 2, "created_at_unix": time.time(), "scope": "posthoc qualitative error analysis only",
        "does_not_select_models_or_tune_protocol": True, "feature_contract_hash": data["feature_contract_hash"],
        "split_hash": data["split_hash"], "research_contract_hash": data["research_contract_hash"],
        "dataset_version": data["manifest"]["dataset_version"], "fixture_warning": "Synthetic test fixture, not research evidence" if data["fixture"] else None,
        "raw_root": str(raw_root), "features": str(data["features"]),
        "family_order": list(data["model_order"]), "model_order": list(data["model_order"]),
        "split": split,
        "selection": {"deterministic": True, "cases_per_category": per_category,
            "max_cases": max_cases,
            "case_cap_priority": "category coverage, target-class diversity, error strength, lexical case ID",
            "window_seconds": window_seconds, "max_contact_frames_per_case": 6,
            "reconstructable_ingredients": (
                "individual lossless frames and crops, per-frame CSV, per-timestep CSV, "
                "aligned NPZ probabilities, label palette, panel images, and combined evidence sheet"
            ),
            "short_behavior_seconds": 2, "long_behavior_seconds": 30, "rare_threshold_train_frames": 1000,
            "rare_counts_source": "All supervised TRAIN labels; test counts never define rarity",
            "train_class_counts": {name: int(n) for name, n in zip(data["schema"]["actions"], data["train_counts"])},
            "ranking": "Window error fraction, model-error count, lexical sequence ID, earliest anchor; one sequence per category; identical windows shared"},
        "categories": categories, "cases": cases, "source_files_sha256": source_files,
        "files_sha256": {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()},
        "generator_sha256": digest(__file__), "provenance": provenance(),
        "manual_review_status": "pending",
        "interpretation_limits": "Error windows are selected after evaluation and are not an independent performance estimate. Crowding, truncation, visual similarity and label ambiguity remain unverified hypotheses until actual image/video inspection is recorded separately. Masked targets are never scored or connected across gaps.",
    }
    write_json(output / "review_manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root")
    parser.add_argument(
        "--comparison",
        help="JSON with split and models [{name, family, seed, evaluation, checkpoint}]",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--features", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases-per-category", type=int, default=2, choices=range(1, 7))
    parser.add_argument("--max-cases", type=int,
                        help="Cap retained cases while prioritizing category and target-class diversity")
    parser.add_argument("--window-seconds", type=float, default=12)
    args = parser.parse_args()
    comparisons = None
    split = args.split
    if args.comparison:
        specification = read_json(args.comparison)
        comparisons = specification["models"]
        split = specification.get("split", split)
    elif not args.root:
        parser.error("--root is required unless --comparison is supplied")
    result = review(args.root, args.features, args.raw_root, args.output,
                    args.cases_per_category, args.window_seconds, comparisons, split,
                    args.max_cases)
    print({"cases": len(result["cases"]), "categories": {k: v["status"] for k, v in result["categories"].items()},
           "manifest": str(Path(args.output).resolve() / "review_manifest.json"), "manual_review": "pending"})


if __name__ == "__main__":
    main()
