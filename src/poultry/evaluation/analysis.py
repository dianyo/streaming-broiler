from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poultry.common import IGNORE, read_json, write_json, valid_runs
from poultry.data.labels import out_of_sight_ids
from poultry.evaluation.metrics import TASMetrics, f1_from_counts, segment_counts, segments


def boundary_counts(predicted, target, tolerance, directed=True):
    def events(labels):
        return [
            (i, int(labels[i - 1]), int(labels[i]))
            for i in range(1, len(labels))
            if labels[i] != labels[i - 1] and labels[i] != IGNORE and labels[i - 1] != IGNORE
        ]

    p, t = events(predicted), events(target)
    candidates = sorted(
        (abs(pi - ti), ti, pi, a, b, j, k)
        for j, (ti, a, b) in enumerate(t)
        for k, (pi, c, d) in enumerate(p)
        if abs(pi - ti) <= tolerance and (not directed or (a, b) == (c, d))
    )
    used_p, used_t, matches = set(), set(), []
    for _, ti, pi, a, b, j, k in candidates:
        if j not in used_t and k not in used_p:
            used_t.add(j)
            used_p.add(k)
            matches.append(
                {
                    "from": a,
                    "to": b,
                    "target_index": ti,
                    "predicted_index": pi,
                    "delay_steps": pi - ti,
                }
            )
    return (len(matches), len(p) - len(matches), len(t) - len(matches)), matches, len(t)


def analyze(evaluation_root, output, config=None):
    root, output = Path(evaluation_root), Path(output)
    config = config or {}
    evaluation = read_json(root / "evaluation.json")
    names = evaluation["label_schema"]["actions"]
    fps = evaluation["sample_fps"]
    oos = out_of_sight_ids(evaluation["label_schema"])
    tolerance = max(1, round(config.get("boundary_tolerance_seconds", 1) * fps))
    boundary_total = np.zeros(3, dtype=np.int64)
    directed_total = np.zeros(3, dtype=np.int64)
    transition_delays = defaultdict(list)
    transition_counts = Counter()
    buckets = {
        "short": TASMetrics(len(names)),
        "medium": TASMetrics(len(names)),
        "long": TASMetrics(len(names)),
        "no_occlusion_nearby": TASMetrics(len(names)),
    }
    phases = {
        bucket: {phase: TASMetrics(len(names)) for phase in ("before", "immediate", "later")}
        for bucket in ("short", "medium", "long")
    }
    events, errors, seq_arrays = [], [], []
    counts = evaluation.get("training_frame_counts")
    if counts is None:
        raise ValueError("Long-tail grouping requires training-set class counts from a checkpoint")
    rare, frequent = config.get("rare_max_frames", 1000), config.get("frequent_min_frames", 10000)
    class_groups = {
        "rare": [i for i, n in enumerate(counts) if n < rare],
        "medium": [i for i, n in enumerate(counts) if rare <= n < frequent],
        "frequent": [i for i, n in enumerate(counts) if n >= frequent],
    }
    tail_segments = {
        group: {overlap: np.zeros(3, dtype=np.int64) for overlap in (0.1, 0.25, 0.5)}
        for group in class_groups
    }
    for row in evaluation["sequences"]:
        with np.load(root / row["prediction_file"], allow_pickle=False) as f:
            arrays = {key: f[key] for key in f.files}
        p, t = arrays["predicted"], arrays["labels"]
        masked_p = p.copy()
        masked_p[t == IGNORE] = IGNORE
        bc, _, _ = boundary_counts(masked_p, t, tolerance, False)
        dc, matches, _ = boundary_counts(masked_p, t, tolerance, True)
        boundary_total += bc
        directed_total += dc
        for i in range(1, len(t)):
            if t[i] != IGNORE and t[i - 1] != IGNORE and t[i] != t[i - 1]:
                transition_counts[(int(t[i - 1]), int(t[i]))] += 1
        for match in matches:
            transition_delays[(match["from"], match["to"])].append(match["delay_steps"] / fps)

        for start, end in valid_runs(t != IGNORE):
            for group, ids in class_groups.items():
                excluded = set(range(len(names))) - set(ids)
                for overlap in tail_segments[group]:
                    tail_segments[group][overlap] += segment_counts(
                        p[start:end], t[start:end], overlap, excluded
                    )
        near = np.zeros(len(t), dtype=bool)
        if oos:
            for start, end in valid_runs(np.isin(t, oos)):
                duration = (end - start) / fps
                bucket = (
                    "short"
                    if duration < config.get("short_occlusion_seconds", 2)
                    else "medium"
                    if duration < config.get("long_occlusion_seconds", 8)
                    else "long"
                )
                before = max(0, start - round(2 * fps))
                immediate = min(len(t), end + round(2 * fps))
                later = min(len(t), end + round(8 * fps))
                near[before:later] = True
                buckets[bucket].update(p[before:later], t[before:later])
                for phase, a, b in (
                    ("before", before, start),
                    ("immediate", end, immediate),
                    ("later", immediate, later),
                ):
                    if b > a:
                        phases[bucket][phase].update(p[a:b], t[a:b])
                recovery = None
                stable = max(1, round(config.get("recovery_stable_seconds", 1) * fps))
                limit = min(len(t), end + round(config.get("max_recovery_seconds", 10) * fps))
                for i in range(end, max(end, limit - stable + 1)):
                    target_window = t[i : i + stable]
                    if (
                        np.all(target_window != IGNORE)
                        and not np.isin(target_window, oos).any()
                        and np.all(p[i : i + stable] == target_window)
                    ):
                        recovery = (i - end) / fps
                        break
                events.append(
                    {
                        "sequence_id": row["sequence_id"],
                        "start_index": start,
                        "end_index": end,
                        "duration_seconds": duration,
                        "bucket": bucket,
                        "recovery_seconds": recovery,
                        "censored": recovery is None,
                        "visible_reappearance": end < len(t)
                        and t[end] != IGNORE
                        and t[end] not in oos,
                    }
                )
        # Keep runs separate; boolean filtering would create artificial TAS boundaries.
        for a, b in valid_runs(~near):
            buckets["no_occlusion_nearby"].update(p[a:b], t[a:b])
        valid = t != IGNORE
        error_rate = float(np.mean(p[valid] != t[valid])) if valid.any() else 0
        errors.append(
            {
                "sequence_id": row["sequence_id"],
                "error_rate": error_rate,
                "invalid_crops": int((~arrays["crop_valid"]).sum()),
                "categories": [
                    category
                    for category, present in (
                        ("occlusion", bool(near.any())),
                        ("partial_or_invalid_crop", bool((~arrays["crop_valid"]).any())),
                        ("rare_behavior", bool(np.isin(t, class_groups["rare"]).any())),
                        ("short_behavior", any(b - a < fps for _, a, b in segments(t, (IGNORE,)))),
                    )
                    if present
                ],
                "manual_review_needed": [
                    "visually_similar",
                    "crowded_background",
                    "label_ambiguity",
                ],
            }
        )
        seq_arrays.append((row["sequence_id"], p, t))
    class_f1 = evaluation["metrics"]["per_class_f1"]
    transition_table = []
    for (a, b), count in transition_counts.most_common():
        delays = transition_delays[(a, b)]
        transition_table.append(
            {
                "from": names[a],
                "to": names[b],
                "count": count,
                "matched": len(delays),
                "missed": count - len(delays),
                "mean_matched_delay_seconds": float(np.mean(delays)) if delays else None,
                "early": sum(d < 0 for d in delays),
                "late": sum(d > 0 for d in delays),
                "delays": delays,
            }
        )
    report = {
        "source": str(root),
        "config": config,
        "boundary_tolerance_seconds": tolerance / fps,
        "boundary_f1": f1_from_counts(*boundary_total),
        "directed_boundary_f1": f1_from_counts(*directed_total),
        "boundary_counts": boundary_total.tolist(),
        "directed_counts": directed_total.tolist(),
        "transitions": transition_table,
        "occlusion_events": events,
        "occlusion_subsets": {key: value.compute() for key, value in buckets.items()},
        "occlusion_phases": {
            key: {phase: metric.compute() for phase, metric in value.items()}
            for key, value in phases.items()
        },
        "long_tail": {
            group: {
                "classes": [names[i] for i in ids],
                "macro_f1": float(np.mean([class_f1[i] for i in ids])) if ids else None,
                **{
                    f"segment_f1_{int(o * 100)}": f1_from_counts(*v)
                    for o, v in tail_segments[group].items()
                },
            }
            for group, ids in class_groups.items()
        },
        "errors": sorted(errors, key=lambda e: -e["error_rate"]),
        "recovery_policy": "First 1s of consecutive correct visible predictions within 10s; unmatched events are censored, never counted as zero delay.",
    }
    write_json(output / "analysis.json", report)
    return report
