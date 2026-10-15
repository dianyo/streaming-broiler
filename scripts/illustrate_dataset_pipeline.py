#!/usr/bin/env python3
"""Illustrate source video -> tracked crops -> labelled sequences -> compute chunks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from poultry.common import IGNORE, digest, read_json, write_json
from poultry.feature_extraction.encoders import crop_rgb


IDENTITY_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def segments(labels):
    labels = np.asarray(labels)
    if not len(labels):
        return []
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [
        (int(labels[start]), int(start), int(end))
        for start, end in zip(edges[:-1], edges[1:], strict=True)
        if labels[start] != IGNORE
    ]


def load_record(root, row):
    with np.load(root / row["sequence_file"], allow_pickle=False) as item:
        arrays = {
            key: item[key]
            for key in ("labels", "frame_indices", "timestamps", "bboxes", "crop_valid")
        }
    if any(len(values) != row["num_frames"] for values in arrays.values()):
        raise ValueError(f"Misaligned prepared sequence: {row['sequence_id']}")
    labels = arrays["labels"]
    valid = labels != IGNORE
    transitions = int(np.sum(valid[1:] & valid[:-1] & (labels[1:] != labels[:-1])))
    unique = len(np.unique(labels[valid]))
    return {
        "row": row,
        **arrays,
        "segments": segments(labels),
        "richness": 3 * unique + min(transitions, 12) + math.log1p(len(labels)),
    }


def choose_observations(observations, count, chunk_steps):
    """Greedily retain visible birds with varied labels, splits, and rich timelines."""
    selected, splits, labels = [], set(), set()
    remaining = list(observations)
    while remaining and len(selected) < count:
        def score(observation):
            record, index = observation
            row = record["row"]
            bbox = record["bboxes"][index]
            area = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            centrality = min(index, len(record["labels"]) - index - 1) / chunk_steps
            return (
                row["split"] not in splits,
                int(record["labels"][index]) not in labels,
                min(1.0, centrality),
                min(1.0, area / 0.005),
                record["richness"],
                row["sequence_id"],
            )

        chosen = max(remaining, key=score)
        remaining.remove(chosen)
        selected.append(chosen)
        splits.add(chosen[0]["row"]["split"])
        labels.add(int(chosen[0]["labels"][chosen[1]]))
    return selected


def candidate_for_video(root, rows, count, minimum_frames, chunk_steps, oos_ids):
    records, by_frame = [], defaultdict(list)
    for row in rows:
        if row["num_frames"] < minimum_frames:
            continue
        record = load_record(root, row)
        records.append(record)
        labels = record["labels"]
        valid = record["crop_valid"] & (labels != IGNORE) & ~np.isin(labels, list(oos_ids))
        finite = np.isfinite(record["bboxes"]).all(axis=1)
        for index in np.flatnonzero(valid & finite):
            by_frame[int(record["frame_indices"][index])].append((record, int(index)))

    best = None
    minimum_count = min(3, count)
    for frame_index, observations in by_frame.items():
        if len(observations) < minimum_count:
            continue
        selected = choose_observations(observations, count, chunk_steps)
        split_count = len({record["row"]["split"] for record, _ in selected})
        label_count = len({int(record["labels"][index]) for record, index in selected})
        centrality = sum(
            min(index, len(record["labels"]) - index - 1) / chunk_steps
            for record, index in selected
        )
        richness = sum(record["richness"] for record, _ in selected)
        score = (len(selected), split_count, label_count, min(centrality, len(selected)), richness)
        if best is None or score > best["score"]:
            best = {
                "video_stem": rows[0]["video_stem"],
                "frame_index": frame_index,
                "selected": selected,
                "score": score,
            }
    return best


def select_example(root, manifest, count, minimum_frames, chunk_steps, video_stem=None):
    schema = read_json(root / "label_schema.json")
    by_video = defaultdict(list)
    for row in manifest["sequences"]:
        if video_stem is None or row["video_stem"] == video_stem:
            by_video[row["video_stem"]].append(row)
    if not by_video:
        raise ValueError(f"No prepared sequences found for video {video_stem!r}")
    candidates = []
    for rows in by_video.values():
        candidate = candidate_for_video(
            root,
            rows,
            count,
            minimum_frames,
            chunk_steps,
            set(schema.get("out_of_sight_ids", [])),
        )
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        raise ValueError(
            "No common visible frame has at least three sufficiently long prepared sequences"
        )
    return max(candidates, key=lambda candidate: candidate["score"])


def decode_frame(video_path, annotation_frame, frame_base, expected_fps):
    import cv2

    native_frame = annotation_frame - frame_base
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open source video: {video_path}")
        actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isclose(actual_fps, expected_fps, rel_tol=0, abs_tol=0.01):
            raise ValueError(f"Unexpected source FPS for {video_path}: {actual_fps}")
        if native_frame < 0 or native_frame >= int(capture.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Frame {annotation_frame} is outside {video_path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, native_frame)
        ok, bgr = capture.read()
        actual_position = capture.get(cv2.CAP_PROP_POS_FRAMES)
        if not ok or not math.isclose(actual_position, native_frame + 1, abs_tol=0.25):
            raise ValueError(f"Exact frame decode failed: {video_path}:{native_frame}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), native_frame
    finally:
        capture.release()


def action_color(label, count):
    import matplotlib.pyplot as plt

    return plt.get_cmap("turbo", max(1, count))(label)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def timeline_window(candidate, manifest, window_seconds):
    selected = candidate["selected"]
    sample_fps = manifest["sample_fps"]
    frame_base = manifest["data_config"]["frame_index_base"]
    source_time = (candidate["frame_index"] - frame_base) / manifest["native_fps"]
    starts = [float(record["timestamps"][0]) for record, _ in selected]
    ends = [float(record["timestamps"][-1]) + 1 / sample_fps for record, _ in selected]
    if window_seconds:
        view_start = max(min(starts), source_time - window_seconds / 2)
        view_end = min(max(ends), source_time + window_seconds / 2)
    else:
        view_start, view_end = min(starts), max(ends)
    if view_end <= view_start:
        raise ValueError("Selected timeline window is empty")
    return source_time, view_start, view_end, starts, ends


def render_annotated_source(frame, selected, schema, output):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(14, frame.shape[1] // 110))
    height, width = frame.shape[:2]
    for order, (record, index) in enumerate(selected, 1):
        bbox = record["bboxes"][index]
        bounds = (
            int(bbox[0] * width),
            int(bbox[1] * height),
            int(bbox[2] * width),
            int(bbox[3] * height),
        )
        color = IDENTITY_COLORS[order - 1]
        line_width = max(3, width // 500)
        draw.rectangle(bounds, outline=color, width=line_width)
        label = schema["actions"][int(record["labels"][index])]
        text = f"S{order} · {label}"
        text_bounds = draw.textbbox((0, 0), text, font=font, stroke_width=1)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        left = max(0, min(width - text_width - 10, bounds[0]))
        top = max(0, bounds[1] - text_height - 10)
        draw.rectangle((left, top, left + text_width + 10, top + text_height + 8), fill=color)
        draw.text((left + 5, top + 3), text, fill="white", font=font, stroke_width=1,
                  stroke_fill="#202020")
    image.save(output)


def render_figure(
    frame,
    candidate,
    schema,
    manifest,
    output,
    chunk_steps,
    window_seconds,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch, Patch, Rectangle

    selected = candidate["selected"]
    action_names = schema["actions"]
    sample_fps = manifest["sample_fps"]
    crop_margin = manifest["data_config"]["crop_margin"]
    source_time, view_start, view_end, starts, ends = timeline_window(
        candidate, manifest, window_seconds
    )

    figure = plt.figure(figsize=(16, 10), facecolor="white")
    outer = figure.add_gridspec(
        2,
        1,
        height_ratios=(1.55, 1),
        hspace=0.28,
        top=0.87,
        bottom=0.22,
        left=0.09,
        right=0.98,
    )
    top = outer[0].subgridspec(1, 2, width_ratios=(1.62, 1), wspace=0.08)
    source_ax = figure.add_subplot(top[0])
    crop_grid = top[1].subgridspec(2, math.ceil(len(selected) / 2), hspace=0.22, wspace=0.12)
    crop_axes = [figure.add_subplot(crop_grid[index]) for index in range(len(selected))]
    timeline_ax = figure.add_subplot(outer[1])

    source_ax.imshow(frame)
    source_ax.set_title(
        f"A  Source video · {candidate['video_stem']} · frame {candidate['frame_index']}",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    source_ax.axis("off")
    frame_height, frame_width = frame.shape[:2]

    present_actions = set()
    timeline_height = 0.62
    y_positions = np.arange(len(selected))[::-1]
    for order, ((record, sample_index), crop_ax, y) in enumerate(
        zip(selected, crop_axes, y_positions, strict=True), 1
    ):
        color = IDENTITY_COLORS[order - 1]
        bbox = record["bboxes"][sample_index]
        x1, y1, x2, y2 = (
            bbox[0] * frame_width,
            bbox[1] * frame_height,
            bbox[2] * frame_width,
            bbox[3] * frame_height,
        )
        source_ax.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2.6)
        )
        label_id = int(record["labels"][sample_index])
        label_name = action_names[label_id]
        source_ax.text(
            x1,
            max(0, y1 - 8),
            f"S{order} · {label_name}",
            color="white",
            fontsize=9,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": color, "edgecolor": "none"},
        )
        crop = crop_rgb(frame, bbox, crop_margin)
        crop_ax.imshow(crop)
        crop_ax.set_title(
            f"S{order} · {record['row']['split']} · track {record['row']['track_id']}\n"
            f"{label_name} at {record['timestamps'][sample_index]:.2f} s",
            fontsize=9,
            color="#172033",
        )
        crop_ax.set_xticks([])
        crop_ax.set_yticks([])
        for spine in crop_ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(3)
        figure.add_artist(
            ConnectionPatch(
                xyA=((x1 + x2) / 2, (y1 + y2) / 2),
                coordsA=source_ax.transData,
                xyB=(0, 0.5),
                coordsB=crop_ax.transAxes,
                arrowstyle="-|>",
                mutation_scale=12,
                color=color,
                linewidth=1.5,
                alpha=0.85,
            )
        )

        sequence_left = max(view_start, starts[order - 1])
        sequence_right = min(view_end, ends[order - 1])
        timeline_ax.broken_barh(
            [(sequence_left, sequence_right - sequence_left)],
            (y - timeline_height / 2, timeline_height),
            facecolors="#D7DAE0",
            edgecolors="#AEB4BE",
            linewidth=0.4,
            hatch="////",
        )
        for action, start, end in record["segments"]:
            segment_start = float(record["timestamps"][start])
            segment_end = float(record["timestamps"][end - 1]) + 1 / sample_fps
            left, right = max(view_start, segment_start), min(view_end, segment_end)
            if right <= left:
                continue
            present_actions.add(action)
            timeline_ax.broken_barh(
                [(left, right - left)],
                (y - timeline_height / 2, timeline_height),
                facecolors=action_color(action, len(action_names)),
                edgecolors="white",
                linewidth=0.25,
            )
            if right - left >= max(4.0, 0.055 * (view_end - view_start)):
                timeline_ax.text(
                    (left + right) / 2,
                    y,
                    action_names[action],
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                    fontweight="bold",
                    path_effects=[],
                )

        for boundary in range(chunk_steps, len(record["labels"]), chunk_steps):
            boundary_time = float(record["timestamps"][boundary])
            if view_start <= boundary_time <= view_end:
                timeline_ax.vlines(
                    boundary_time,
                    y - timeline_height / 2,
                    y + timeline_height / 2,
                    colors="#101827",
                    linestyles=(0, (2, 2)),
                    linewidth=1.4,
                )
        timeline_ax.plot(
            [max(view_start, starts[order - 1]), min(view_end, ends[order - 1])],
            [y - 0.40, y - 0.40],
            color=color,
            linewidth=3,
            solid_capstyle="butt",
        )

    timeline_ax.axvline(source_time, color="#C1121F", linewidth=1.8, zorder=0)
    timeline_ax.set_xlim(view_start, view_end)
    timeline_ax.set_ylim(-0.75, len(selected) - 0.25)
    timeline_ax.set_yticks(
        y_positions,
        [
            f"S{order} · {record['row']['split']} · track {record['row']['track_id']}\n"
            f"{len(record['labels']) / sample_fps:.1f} s full sequence"
            for order, (record, _) in enumerate(selected, 1)
        ],
    )
    timeline_ax.set_xlabel("Source-video time (seconds)")
    timeline_ax.set_title(
        "C  Ground-truth action segments and sequence-local chunk boundaries",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    timeline_ax.grid(axis="x", color="#CBD2DC", alpha=0.55, linewidth=0.7)
    timeline_ax.spines[["top", "right", "left"]].set_visible(False)
    timeline_ax.tick_params(axis="y", length=0, pad=8, labelsize=9)

    legend = [
        Patch(facecolor=action_color(action, len(action_names)), label=action_names[action])
        for action in sorted(present_actions)
    ]
    legend.extend(
        [
            Patch(facecolor="#D7DAE0", edgecolor="#AEB4BE", hatch="////",
                  label="ignored/unlabelled"),
            Line2D(
                [0],
                [0],
                color="#101827",
                linestyle=(0, (2, 2)),
                label="256-frame chunk boundary",
            ),
            Line2D([0], [0], color="#C1121F", label="displayed source frame"),
        ]
    )
    figure.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=min(6, len(legend)),
        frameon=False,
        fontsize=8,
    )
    figure.text(
        0.655,
        0.925,
        "B  Per-track crops used by the visual encoder",
        fontsize=13,
        fontweight="bold",
        ha="center",
    )
    figure.suptitle(
        "From source video to temporal action-segmentation sequences",
        fontsize=18,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.022,
        f"Prepared at {sample_fps} Hz · crop margin {crop_margin:.0%} · "
        f"chunk length {chunk_steps} frames ({chunk_steps / sample_fps:.1f} s). "
        "Chunks partition computation; they do not define labels or reset streaming state.",
        ha="center",
        fontsize=9,
        color="#394150",
    )
    figure.savefig(output / "dataset_pipeline_illustration.png", dpi=200, bbox_inches="tight")
    figure.savefig(output / "dataset_pipeline_illustration.pdf", bbox_inches="tight")
    plt.close(figure)


def render_timeline_ribbon(
    record,
    panel_id,
    schema,
    manifest,
    output,
    chunk_steps,
    source_time,
    view_start,
    view_end,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample_fps = manifest["sample_fps"]
    figure, axis = plt.subplots(figsize=(12, 0.72), facecolor="none")
    figure.subplots_adjust(left=0.08, right=0.995, bottom=0.05, top=0.95)
    axis.set_facecolor("none")
    start = max(view_start, float(record["timestamps"][0]))
    end = min(view_end, float(record["timestamps"][-1]) + 1 / sample_fps)
    axis.broken_barh(
        [(start, end - start)],
        (0.12, 0.76),
        facecolors="#D7DAE0",
        edgecolors="#AEB4BE",
        linewidth=0.5,
        hatch="////",
    )
    for action, segment_start, segment_end in record["segments"]:
        left = max(view_start, float(record["timestamps"][segment_start]))
        right = min(
            view_end,
            float(record["timestamps"][segment_end - 1]) + 1 / sample_fps,
        )
        if right <= left:
            continue
        axis.broken_barh(
            [(left, right - left)],
            (0.12, 0.76),
            facecolors=action_color(action, len(schema["actions"])),
            edgecolors="white",
            linewidth=0.3,
        )
        if right - left >= max(4.0, 0.055 * (view_end - view_start)):
            axis.text(
                (left + right) / 2,
                0.5,
                schema["actions"][action],
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
    for boundary in range(chunk_steps, len(record["labels"]), chunk_steps):
        boundary_time = float(record["timestamps"][boundary])
        if view_start <= boundary_time <= view_end:
            axis.vlines(
                boundary_time,
                0.12,
                0.88,
                colors="#101827",
                linestyles=(0, (2, 2)),
                linewidth=1.4,
            )
    if view_start <= source_time <= view_end:
        axis.axvline(source_time, color="#C1121F", linewidth=1.7)
    axis.set_xlim(view_start, view_end)
    axis.set_ylim(0, 1)
    axis.axis("off")
    figure.savefig(output / f"{panel_id}.png", dpi=220, transparent=True)
    plt.close(figure)


def render_timeline_axis(output, view_start, view_end):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(12, 0.7), facecolor="none")
    figure.subplots_adjust(left=0.08, right=0.995, bottom=0.44, top=0.98)
    axis.set_facecolor("none")
    axis.set_xlim(view_start, view_end)
    axis.set_ylim(0, 1)
    axis.set_yticks([])
    axis.set_xlabel("Source-video time (seconds)", fontsize=9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="x", labelsize=8)
    figure.savefig(output / "shared_time_axis.png", dpi=220, transparent=True)
    plt.close(figure)


def latex_skeleton(candidate):
    sequence_rows = []
    crop_rows = []
    color_rows = []
    for order, (record, _) in enumerate(candidate["selected"], 1):
        panel = f"S{order}"
        color = IDENTITY_COLORS[order - 1].lstrip("#")
        color_rows.append(f"\\definecolor{{seq{panel}}}{{HTML}}{{{color}}}")
        crop_rows.append(
            f"\\fcolorbox{{seq{panel}}}{{white}}{{\\includegraphics[width=.18\\textwidth]"
            f"{{crops/{panel}.png}}}}"
        )
        sequence_rows.append(
            f"\\textcolor{{seq{panel}}}{{\\textbf{{{panel}}}}} "
            f"({record['row']['split']}, track {record['row']['track_id']}) & "
            f"\\includegraphics[width=.78\\textwidth]{{timelines/{panel}.png}} \\\\"
        )
    crop_table = "\n".join(
        " & ".join(crop_rows[start:start + 2]) + " \\\\"
        for start in range(0, len(crop_rows), 2)
    )
    return (
        "% Add to the preamble: \\usepackage{graphicx,subcaption,xcolor,array}\n"
        "% Paths below are relative to this ingredients directory.\n"
        + "\n".join(color_rows)
        + "\n\n\\begin{figure*}[t]\n\\centering\n"
        "\\begin{subfigure}[t]{.57\\textwidth}\n"
        "  \\includegraphics[width=\\linewidth]{source_frame_annotated.png}\n"
        "  \\caption{Representative decoded source-video frame.}\n"
        "\\end{subfigure}\\hfill\n"
        "\\begin{subfigure}[t]{.40\\textwidth}\n"
        "  \\centering\n  \\begin{tabular}{cc}\n"
        f"  {crop_table}\n"
        "  \\end{tabular}\n"
        "  \\caption{Per-track crops at the displayed frame.}\n"
        "\\end{subfigure}\n\n"
        "\\vspace{2mm}\n"
        "\\begin{tabular}{>{\\raggedleft\\arraybackslash}p{.17\\textwidth} "
        "p{.79\\textwidth}}\n"
        + "\n".join(sequence_rows)
        + "\n& \\includegraphics[width=.78\\textwidth]{timelines/shared_time_axis.png} \\\\\n"
        "\\end{tabular}\n"
        "\\caption{Replace this text with the supplied suggested caption.}\n"
        "\\label{fig:data-construction}\n"
        "\\end{figure*}\n"
    )


def export_ingredients(frame, candidate, schema, manifest, output, chunk_steps, window_seconds):
    from matplotlib.colors import to_hex
    from PIL import Image

    crops_dir = output / "crops"
    timelines_dir = output / "timelines"
    crops_dir.mkdir(parents=True, exist_ok=True)
    timelines_dir.mkdir(parents=True, exist_ok=True)
    source_time, view_start, view_end, _, _ = timeline_window(
        candidate, manifest, window_seconds
    )
    sample_fps = manifest["sample_fps"]
    crop_margin = manifest["data_config"]["crop_margin"]
    sequence_rows, bbox_rows, segment_rows, chunk_rows = [], [], [], []
    used_actions = set()
    for order, (record, index) in enumerate(candidate["selected"], 1):
        panel = f"S{order}"
        row = record["row"]
        action = int(record["labels"][index])
        bbox = record["bboxes"][index]
        Image.fromarray(crop_rgb(frame, bbox, crop_margin)).save(crops_dir / f"{panel}.png")
        render_timeline_ribbon(
            record,
            panel,
            schema,
            manifest,
            timelines_dir,
            chunk_steps,
            source_time,
            view_start,
            view_end,
        )
        sequence_rows.append(
            {
                "panel_id": panel,
                "sequence_id": row["sequence_id"],
                "split": row["split"],
                "track_id": row["track_id"],
                "num_frames": row["num_frames"],
                "duration_seconds": round(row["num_frames"] / sample_fps, 6),
                "source_sample_index": index,
                "source_time_seconds": round(float(record["timestamps"][index]), 6),
                "source_action_id": action,
                "source_action": schema["actions"][action],
                "identity_color_hex": IDENTITY_COLORS[order - 1],
            }
        )
        bbox_rows.append(
            {
                "panel_id": panel,
                "x1_normalized": float(bbox[0]),
                "y1_normalized": float(bbox[1]),
                "x2_normalized": float(bbox[2]),
                "y2_normalized": float(bbox[3]),
                "identity_color_hex": IDENTITY_COLORS[order - 1],
            }
        )
        for action_id, start, end in record["segments"]:
            start_seconds = float(record["timestamps"][start])
            end_seconds = float(record["timestamps"][end - 1]) + 1 / sample_fps
            in_window = end_seconds > view_start and start_seconds < view_end
            used_actions.add(action_id)
            segment_rows.append(
                {
                    "panel_id": panel,
                    "action_id": action_id,
                    "action": schema["actions"][action_id],
                    "start_sample": start,
                    "end_sample_exclusive": end,
                    "start_seconds": round(start_seconds, 6),
                    "end_seconds_exclusive": round(end_seconds, 6),
                    "duration_seconds": round((end - start) / sample_fps, 6),
                    "visible_start_seconds": (
                        round(max(view_start, start_seconds), 6) if in_window else ""
                    ),
                    "visible_end_seconds": (
                        round(min(view_end, end_seconds), 6) if in_window else ""
                    ),
                    "inside_display_window": in_window,
                }
            )
        for chunk_number, boundary in enumerate(
            range(chunk_steps, len(record["labels"]), chunk_steps), 1
        ):
            boundary_seconds = float(record["timestamps"][boundary])
            chunk_rows.append(
                {
                    "panel_id": panel,
                    "boundary_number": chunk_number,
                    "sample_index": boundary,
                    "time_seconds": round(boundary_seconds, 6),
                    "inside_display_window": view_start <= boundary_seconds <= view_end,
                }
            )

    render_timeline_axis(timelines_dir, view_start, view_end)
    action_rows = [
        {
            "action_id": action_id,
            "action": action,
            "color_hex": to_hex(action_color(action_id, len(schema["actions"]))),
            "present_in_selected_sequences": action_id in used_actions,
        }
        for action_id, action in enumerate(schema["actions"])
    ]
    write_csv(output / "selected_sequences.csv", sequence_rows)
    write_csv(output / "source_bboxes.csv", bbox_rows)
    write_csv(output / "action_segments.csv", segment_rows)
    write_csv(output / "chunk_boundaries.csv", chunk_rows)
    write_csv(output / "action_colors.csv", action_rows)
    (output / "latex_assembly_skeleton.tex").write_text(latex_skeleton(candidate))
    (output / "README.md").write_text(
        "# LaTeX assembly ingredients\n\n"
        "- `source_frame.png`: untouched decoded RGB frame.\n"
        "- `source_frame_annotated.png`: optional ready-labelled source panel.\n"
        "- `crops/S*.png`: raw per-track margin crops with no embedded border or text.\n"
        "- `timelines/S*.png`: transparent, identically scaled label ribbons.\n"
        "- `timelines/shared_time_axis.png`: shared axis for stacking under the ribbons.\n"
        "- `source_bboxes.csv`: normalized image coordinates with an upper-left origin.\n"
        "- `action_segments.csv`: exact start/end samples and seconds; ends are exclusive.\n"
        "- `chunk_boundaries.csv`: exact boundary samples/times and window visibility.\n"
        "- `action_colors.csv` and `selected_sequences.csv`: label and identity mappings.\n"
        "- `latex_assembly_skeleton.tex` is a layout starting point, not a standalone document.\n"
        f"- Timeline display range: {view_start:.3f} to {view_end:.3f} seconds.\n"
    )
    return {
        "source_time_seconds": source_time,
        "timeline_view_start_seconds": view_start,
        "timeline_view_end_seconds": view_end,
        "component_files": [
            str(path.relative_to(output))
            for path in sorted(output.rglob("*"))
            if path.is_file()
        ],
    }


def build_caption(candidate, manifest, chunk_steps):
    sample_fps = manifest["sample_fps"]
    return (
        "Task and data construction. (A) A representative frame decoded from the original source "
        f"video ({candidate['video_stem']}); colored boxes identify individual bird tracks. "
        "(B) Each track is converted to a margin-expanded bird crop before visual feature "
        f"extraction. (C) Track observations are sampled at {sample_fps} Hz and retain their "
        "temporally aligned categorical action annotations. Adjacent observations with the same "
        "label form action segments. Dashed lines mark sequence-local "
        f"{chunk_steps}-frame ({chunk_steps / sample_fps:.1f}-s) compute chunks. Model state is "
        "carried across chunk boundaries; during training it is detached there for truncated "
        "back-propagation, so chunks are not additional labels or independent sequences.\n"
    )


def run(
    features,
    raw_root,
    output,
    count,
    minimum_frames,
    chunk_steps,
    window_seconds,
    video_stem=None,
    composite_preview=False,
):
    features, output = Path(features), Path(output)
    manifest = read_json(features / "manifest.json")
    schema = read_json(features / "label_schema.json")
    raw_root = Path(raw_root) if raw_root is not None else Path(manifest["raw_root"])
    if chunk_steps < 1 or count < 3 or count > len(IDENTITY_COLORS):
        raise ValueError("Use a positive chunk size and between 3 and 6 sequences")
    if minimum_frames < 1 or window_seconds < 0:
        raise ValueError(
            "Minimum sequence frames must be positive; window seconds cannot be negative"
        )
    candidate = select_example(
        features, manifest, count, minimum_frames, chunk_steps, video_stem
    )
    first_row = candidate["selected"][0][0]["row"]
    video_path = raw_root / first_row["video_file"]
    frame, native_frame = decode_frame(
        video_path,
        candidate["frame_index"],
        manifest["data_config"]["frame_index_base"],
        manifest["native_fps"],
    )
    output.mkdir(parents=True, exist_ok=True)

    from PIL import Image

    Image.fromarray(frame).save(output / "source_frame.png")
    render_annotated_source(
        frame, candidate["selected"], schema, output / "source_frame_annotated.png"
    )
    (output / "suggested_caption.txt").write_text(
        build_caption(candidate, manifest, chunk_steps)
    )
    ingredient_layout = export_ingredients(
        frame, candidate, schema, manifest, output, chunk_steps, window_seconds
    )
    if composite_preview:
        render_figure(
            frame, candidate, schema, manifest, output, chunk_steps, window_seconds
        )
    selected_rows = []
    for order, (record, index) in enumerate(candidate["selected"], 1):
        row = record["row"]
        selected_rows.append(
            {
                "panel_id": f"S{order}",
                "sequence_id": row["sequence_id"],
                "split": row["split"],
                "track_id": row["track_id"],
                "num_frames": row["num_frames"],
                "sample_index_at_source_frame": index,
                "action_id_at_source_frame": int(record["labels"][index]),
                "action_at_source_frame": schema["actions"][int(record["labels"][index])],
                "bbox_at_source_frame": record["bboxes"][index].tolist(),
                "sequence_sha256": row["sequence_sha256"],
                "feature_sha256": row.get("feature_sha256"),
            }
        )
    metadata = {
        "dataset_version": manifest["dataset_version"],
        "source_fingerprint": manifest["source_fingerprint"],
        "manifest_sha256": digest(features / "manifest.json"),
        "label_schema_sha256": digest(features / "label_schema.json"),
        "video_stem": candidate["video_stem"],
        "video_path": str(video_path.resolve()),
        "video_sha256": digest(video_path),
        "annotation_frame_index": candidate["frame_index"],
        "decoded_native_frame_index": native_frame,
        "decoded_rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
        "source_frame_png_sha256": digest(output / "source_frame.png"),
        "sample_fps": manifest["sample_fps"],
        "native_fps": manifest["native_fps"],
        "chunk_steps": chunk_steps,
        "chunk_seconds": chunk_steps / manifest["sample_fps"],
        "crop_margin": manifest["data_config"]["crop_margin"],
        "timeline_window_seconds": window_seconds or None,
        "composite_preview_generated": composite_preview,
        "ingredient_layout": ingredient_layout,
        "selection": {
            "method": (
                "Deterministic maximum over common visible sampled frames, prioritizing sequence "
                "count, split diversity, action diversity, centrality, and timeline richness."
            ),
            "score": list(candidate["score"]),
            "requested_video_stem": video_stem,
            "minimum_sequence_frames": minimum_frames,
        },
        "sequences": selected_rows,
        "artifacts": {
            str(path.relative_to(output)): {"sha256": digest(path), "bytes": path.stat().st_size}
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "illustration_manifest.json"
        },
    }
    write_json(output / "illustration_manifest.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--video-stem", help="Pin a source video instead of deterministic auto-selection"
    )
    parser.add_argument("--sequences", type=int, default=4)
    parser.add_argument("--minimum-sequence-frames", type=int, default=256)
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=180,
        help="Aligned timeline window; use 0 for the full selected sequences",
    )
    parser.add_argument(
        "--composite-preview",
        action="store_true",
        help="Also render the monolithic PNG/PDF preview; components are always exported",
    )
    args = parser.parse_args()
    result = run(
        args.features,
        args.raw_root,
        args.output,
        args.sequences,
        args.minimum_sequence_frames,
        args.chunk_steps,
        args.window_seconds,
        args.video_stem,
        args.composite_preview,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "video_stem": result["video_stem"],
                "annotation_frame_index": result["annotation_frame_index"],
                "sequences": [row["sequence_id"] for row in result["sequences"]],
                "composite_preview_generated": result["composite_preview_generated"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
