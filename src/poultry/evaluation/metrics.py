"""TAS metrics with one-to-one segment matching, computed within each sequence."""

from __future__ import annotations

import numpy as np

from poultry.common import IGNORE, valid_runs


def segments(labels, exclude=()):
    labels = np.asarray(labels)
    if len(labels) == 0:
        return []
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [
        (int(labels[a]), int(a), int(b))
        for a, b in zip(edges[:-1], edges[1:])
        if labels[a] not in exclude
    ]


def edit_score(predicted, target, exclude=()):
    p = [s[0] for s in segments(predicted, exclude)]
    t = [s[0] for s in segments(target, exclude)]
    prev = list(range(len(t) + 1))
    for i, a in enumerate(p, 1):
        current = [i]
        for j, b in enumerate(t, 1):
            current.append(min(current[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = current
    return 100 * (1 - prev[-1] / max(len(p), len(t))) if p or t else 100.0


def segment_counts(predicted, target, overlap, exclude=()):
    p, t = segments(predicted, exclude), segments(target, exclude)
    used, tp = set(), 0
    for label, start, end in p:
        scores = []
        for i, (tl, ts, te) in enumerate(t):
            intersection = max(0, min(end, te) - max(start, ts))
            union = max(end, te) - min(start, ts)
            scores.append(intersection / union if tl == label and i not in used else 0)
        if scores and max(scores) >= overlap:
            idx = int(np.argmax(scores))
            used.add(idx)
            tp += 1
    return tp, len(p) - tp, len(t) - tp


def f1_from_counts(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return float(100 * 2 * tp / denominator) if denominator else 0.0


class TASMetrics:
    def __init__(self, num_classes, exclude_segments=()):
        self.num_classes = num_classes
        self.exclude = tuple(exclude_segments)
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.segment_counts = {o: np.zeros(3, dtype=np.int64) for o in (0.1, 0.25, 0.5)}
        self.edits = []
        self.sequence_metrics = {}

    def update(self, predicted, target, sequence_id=None):
        p, t = np.asarray(predicted), np.asarray(target)
        if p.shape != t.shape or p.ndim != 1:
            raise ValueError("Metrics require equal one-dimensional prediction and target arrays")
        valid = t != IGNORE
        if np.any((t[valid] < 0) | (t[valid] >= self.num_classes)) or np.any(
            (p[valid] < 0) | (p[valid] >= self.num_classes)
        ):
            raise ValueError("Class id is outside taxonomy")
        np.add.at(self.confusion, (t[valid], p[valid]), 1)
        local = {o: np.zeros(3, dtype=np.int64) for o in self.segment_counts}
        edits = []
        for start, end in valid_runs(valid):
            edits.append(edit_score(p[start:end], t[start:end], self.exclude))
            for overlap in local:
                local[overlap] += segment_counts(p[start:end], t[start:end], overlap, self.exclude)
        if edits:
            # Equal weight per sequence; ignored gaps cannot create transitions.
            score = float(np.mean(edits))
            self.edits.append(score)
        else:
            score = None
        for overlap, counts in local.items():
            self.segment_counts[overlap] += counts
        if sequence_id is not None:
            self.sequence_metrics[sequence_id] = {
                "accuracy": float(100 * np.mean(p[valid] == t[valid])) if valid.any() else None,
                "edit": score,
                "labelled_frames": int(valid.sum()),
                **{
                    f"segment_f1_{int(o * 100)}": f1_from_counts(*counts)
                    for o, counts in local.items()
                },
            }

    def compute(self):
        tp = np.diag(self.confusion)
        support = self.confusion.sum(1)
        predicted = self.confusion.sum(0)
        precision = np.divide(
            tp, predicted, out=np.zeros(self.num_classes, dtype=float), where=predicted > 0
        )
        recall = np.divide(
            tp, support, out=np.zeros(self.num_classes, dtype=float), where=support > 0
        )
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(self.num_classes),
            where=precision + recall > 0,
        )
        present = support > 0
        return {
            "accuracy": 100 * float(tp.sum() / support.sum()) if support.sum() else 0.0,
            "macro_f1": 100 * float(f1.mean()),
            "macro_f1_present": 100 * float(f1[present].mean()) if present.any() else 0.0,
            "macro_policy": "all frozen taxonomy classes, absent classes score zero; present-only also reported",
            "edit": float(np.mean(self.edits)) if self.edits else 0.0,
            **{
                f"segment_f1_{int(o * 100)}": f1_from_counts(*counts)
                for o, counts in self.segment_counts.items()
            },
            "per_class_precision": (precision * 100).tolist(),
            "per_class_recall": (recall * 100).tolist(),
            "per_class_f1": (f1 * 100).tolist(),
            "per_class_support": support.tolist(),
            "confusion": self.confusion.tolist(),
            "per_sequence": self.sequence_metrics,
        }
