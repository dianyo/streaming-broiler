#!/usr/bin/env python3
"""Build an offline researcher report exclusively from verified measured results."""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
import textwrap
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poultry.common import digest, read_json, write_json
from poultry.experiments import _validate_contract, verified_tasks


METRICS = ["macro_f1", "accuracy", "edit", "segment_f1_10", "segment_f1_25", "segment_f1_50"]
NAMES = ["Macro-F1", "Accuracy", "Edit", "F1@10", "F1@25", "F1@50"]


def average(values):
    return {"mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n": len(values)}


def number(value):
    if isinstance(value, dict) and "mean" in value:
        return f"{value['mean']:.2f}" + (f" ± {value['sd']:.2f}" if value["sd"] is not None else " (n=1)")
    if isinstance(value, float):
        return f"{value:.3f}"
    return "N/A / no support" if value is None else str(value)


def checked_artifacts(directory, manifest, result):
    """Bind supplementary evidence to this frozen experiment and its bytes."""
    if manifest["research_contract_hash"] != result["contract_hash"]:
        raise ValueError("Supplement uses a different research contract")
    if manifest["feature_contract_hash"] != result["provenance"]["feature_contract_hash"]:
        raise ValueError("Supplement uses a different feature contract")
    for relative, expected in manifest["files_sha256"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unsafe supplementary artifact path")
        if digest(Path(directory) / path) != expected:
            raise ValueError(f"Supplementary checksum mismatch: {relative}")


def checked_review_notes(notes, reviewed, manifest_sha, result):
    """Require recorded inspection of every checksummed qualitative case."""
    if notes.get("research_contract_hash") != result["contract_hash"]:
        raise ValueError("Researcher notes use a different research contract")
    if notes.get("review_manifest_sha256") != manifest_sha:
        raise ValueError("Researcher notes do not bind the actual review manifest")
    entries = notes.get("reviewed_cases", [])
    by_id = {entry["case_id"]: entry for entry in entries}
    expected = {case["case_id"] for case in reviewed["cases"]}
    if len(by_id) != len(entries) or set(by_id) != expected:
        raise ValueError("Record every qualitative case exactly once")
    for case in reviewed["cases"]:
        entry = by_id[case["case_id"]]
        sheet = case["images"]["evidence_sheet"]
        if entry.get("evidence_sheet_sha256") != reviewed["files_sha256"][sheet]:
            raise ValueError("Case inspection does not bind its evidence sheet")
        if not isinstance(entry.get("inspection_scope"), str) or not entry["inspection_scope"].strip():
            raise ValueError("Case inspection scope is missing")
        observations = entry.get("observations")
        if not isinstance(observations, list) or not observations or any(
                not isinstance(item, str) or not item.strip() for item in observations):
            raise ValueError("Case inspection observations are missing")
    no_cases = {name for name, value in reviewed["categories"].items() if value["status"] == "no_case"}
    acknowledged = notes.get("no_case_categories", [])
    if len(set(acknowledged)) != len(acknowledged) or set(acknowledged) != no_cases:
        raise ValueError("Explicitly acknowledge every category without a selected case")
    interpretation = notes.get("interpretation", {})
    if not isinstance(interpretation, dict) or not interpretation or any(
            not isinstance(value, str) or not value.strip() for value in interpretation.values()):
        raise ValueError("Researcher interpretation is missing")
    return by_id


def collect(root, partial=False):
    root = Path(root).resolve()
    plan = read_json(root / "research_manifest.json")
    _validate_contract(plan, verify_content=True)
    receipts = verified_tasks(plan, root)
    pending = [task["id"] for task in plan["tasks"] if task["id"] not in receipts]
    if pending and not partial:
        raise ValueError(f"Final report requires every frozen task: {len(pending)} remain pending")
    groups, analyses, systems, training, live, comparisons = defaultdict(list), defaultdict(list), [], [], [], []
    for task in plan["tasks"]:
        if task["id"] not in receipts:
            continue
        output = Path(task["output"])
        suite = task["id"].split("/")[0]
        if task["kind"] == "evaluate":
            value = read_json(output / "evaluation.json")
            # Every group retains the exact protocol and model configuration.
            key = (suite, value["model"]["family"],
                   json.dumps(value["model"]["config"], sort_keys=True),
                   json.dumps({k: v for k, v in value["protocol"].items() if k != "seed"}, sort_keys=True),
                   value.get("oracle_occlusion_reset_seconds"))
            groups[key].append(value)
        elif task["kind"] == "analyze":
            analyses[suite].append(read_json(output / "analysis.json"))
        elif task["kind"] == "benchmark":
            measured = read_json(output / "benchmark.json")
            for row in measured["measurements"]:
                systems.append({"suite": suite, "task": task["id"],
                                "seed": int(next(p[4:] for p in task["id"].split("/") if p.startswith("seed"))),
                                "scope": measured["scope"],
                                "hardware": measured.get("hardware_label"), **row})
        elif task["kind"] == "train":
            history = read_json(output / "history.json")
            run = read_json(output / "run.json")
            training.append({"task": task["id"], "family": run["model"]["family"],
                             "epochs": len(history), "best_validation_macro_f1": max(
                                 h["validation"]["macro_f1"] for h in history),
                             "elapsed_seconds": receipts[task["id"]]["elapsed_seconds"],
                             "peak_gpu_bytes": max((h["training_peak_gpu_bytes"] for h in history
                                 if h.get("training_peak_gpu_bytes") is not None), default=None),
                             "source": str(output)})
        elif task["kind"] == "infer-video":
            live.append(read_json(output / "live_profile.json"))
        elif task["kind"] == "compare-predictions":
            comparisons.append({"task": task["id"], **read_json(output / "comparison.json")})
    quality = []
    for (suite, family, config, protocol, oracle), members in groups.items():
        seeds = [v["training_config"]["seed"] for v in members]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in report group: {suite}/{family}/{protocol}")
        row = {"suite": suite, "family": family, "config": json.loads(config),
               "protocol": json.loads(protocol), "oracle_reset_seconds": oracle,
               "seeds": sorted(seeds), "parameters": members[0]["model"]["parameters"]}
        row.update({metric: average([v["metrics"][metric] for v in members]) for metric in METRICS})
        row["per_class_f1"] = [average([v["metrics"]["per_class_f1"][i] for v in members])
                               for i in range(len(members[0]["label_schema"]["actions"]))]
        row["per_class_support"] = members[0]["metrics"]["per_class_support"]
        row["label_names"] = members[0]["label_schema"]["actions"]
        quality.append(row)
    feature_manifest = read_json(Path(plan["contract"]["features"]) / "manifest.json")
    audit_task = next((task for task in plan["tasks"] if task["kind"] == "audit" and task["id"] in receipts), None)
    dataset = read_json(Path(audit_task["output"]) / "dataset_statistics.json") if audit_task else None
    return {"created_at": datetime.now(timezone.utc).isoformat(), "complete": not pending,
            "verified_tasks": len(receipts), "total_tasks": len(plan["tasks"]), "pending_tasks": pending,
            "contract_hash": plan["contract_hash"], "deferred": plan["deferred"],
            "stretch": plan["stretch"], "quality": quality, "systems": systems,
            "training": training, "analyses": dict(analyses), "live": live, "comparisons": comparisons,
            "provenance": plan["contract"], "feature_contract": feature_manifest["feature_contract"],
            "dataset": dataset, "generator_sha256": digest(__file__)}


def render(result, root, output, tracking=None, notes=None, review=None, operations=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sections = []

    def paragraph(title, body):
        sections.append(("text", title, body))

    def table(title, headers, rows):
        if rows:
            sections.append(("table", title, (headers, [[number(v) for v in row] for row in rows])))

    complete = result["complete"]
    paragraph("Streaming broiler behavior segmentation: GPU research report",
              f"{'Completed frozen GPU protocol' if complete else 'Checkpoint report; unfinished experiments remain pending'}. "
              f"Generated {result['created_at']}. Verified {result['verified_tasks']}/{result['total_tasks']} tasks. "
              "Jetson measurements are deferred at the user's request.")
    main = [r for r in result["quality"] if r["suite"] == "main"]
    feature = result.get("feature_contract", {})
    spec = result["provenance"].get("spec", {})
    controls = spec.get("training", {})
    encoder_name = feature.get("encoder", {}).get("model", "unspecified")
    class_count = len(main[0]["label_names"]) if main else len((result.get("dataset") or {}).get("per_class", {}))
    abstract = ("We compare a frame classifier, causal TCN, causal Transformer, Mamba-2 and Gated DeltaNet "
                f"on continuous provided broiler tracks using a shared frozen {encoder_name} encoder and "
                f"the full released taxonomy ({class_count} actions). The frozen seeds {spec.get('seeds')} "
                "quantify training variation. Exact context replay, cache "
                "truncation, state reset and ground-truth-dependent occlusion resets are separate interventions.")
    if main:
        best = max(main, key=lambda r: r["macro_f1"]["mean"])
        abstract += (f" The highest observed main-test macro-F1 is {number(best['macro_f1'])}% "
                     f"for {best['family']}; ranking is interpreted alongside segmentation quality, "
                     "capacity controls and streaming costs. Seed variation does not measure uncertainty across "
                     "independent farms or physical birds.")
    paragraph("Abstract", abstract)
    paragraph("Research question and protocol",
              "Do bounded recurrent states provide useful segmentation quality and accuracy/efficiency scaling "
              "relative to attention and convolution? All primary heads use identical cached observations, "
              "taxonomy, official track assignments, AdamW controls and validation selection. The frozen "
              f"budget is {controls.get('epochs')} epochs with patience {controls.get('patience')}; "
              "best checkpoints are selected by validation macro-F1. "
              f"Training AMP is configured as {controls.get('amp')}. Stored features and accuracy inference "
              "use FP32; accuracy "
              "chunk/replay paths pass per-frame output/state/decision parity gates. Published systems timings "
              "measure the streaming API and are separate from batched accuracy acceleration. "
              f"The common encoder uses explicit {feature.get('encoder', {}).get('compute_dtype', 'float32')} "
              "forward computation and stores FP32 features. "
              "DINOv3 remains access-gated; DINOv2 weights and preprocessing are fingerprinted.")
    statistics = result.get("dataset")
    if statistics:
        paragraph("Dataset and label policy",
                  f"The verified audit contains {statistics['video_count']} eligible videos, "
                  f"{statistics['tracked_birds']} usable track IDs, {statistics['usable_sequences']} "
                  f"continuous fragments and {statistics['total_sampled_frames']} sampled observations "
                  f"at {statistics['sample_fps']} Hz. Canonical track split assignments are preserved; this is not a "
                  "reproduction of the upstream equal-sized CUT preprocessing. IAA clips reuse local track "
                  "IDs and are excluded before schema discovery. Annotation indices are unchanged. "
                  "Rows outside verified video bounds are dropped and logged in the filtering report. Invalid visible crops mask "
                  f"supervision; missing-crop features are zero. The full schema retains all {class_count} released action "
                  "strings; no post-test label merging occurs. Track-level splitting does not establish "
                  "disjoint physical birds, recording sessions or farms.")
        split_rows = []
        for split, counts in statistics["per_split_class_counts"].items():
            values = list(counts.values()) if isinstance(counts, dict) else counts
            present = sum(count > 0 for count in values)
            split_rows.append([split, sum(values), present, class_count,
                               100 * present / class_count if class_count else None])
        table("Split support and full-taxonomy ceiling", ["Split", "Labelled observations", "Present classes", "Schema classes", "Ideal full macro-F1 %"], split_rows)
        paragraph("Class sparsity",
                  f"Maximum/minimum nonzero class frequency ratio is {statistics['imbalance_max_min_nonzero']:.1f}. "
                  "The ideal full-taxonomy ceiling assigns zero F1 to classes absent from the evaluated split; "
                  "it is a metric convention rather than a limitation on accuracy among present classes. "
                  "The official protocol's test support is reported explicitly instead of silently dropping "
                  "absent classes or merging rare labels.")
    table("Main temporal segmentation comparison (%)", ["Model", "Params", *NAMES],
          [[r["family"], r["parameters"], *[r[m] for m in METRICS]] for r in main])
    paragraph("How to read the results",
              "All scores use percentages. Macro-F1 includes the entire frozen action schema, including "
              "classes absent from test; present-class scores answer a different question. Mean ± sample "
              "standard deviation describes the observed seeds. A small seed difference alone is not evidence "
              "of generalization. Frame accuracy can hide the severe class imbalance. Edit and segmental F1 "
              "assess temporal fragmentation and overlap; boundary and recovery measures are reported separately.")
    for suite, title in (("capacity", "Capacity-matched control"),
                         ("capacity_sizes", "Recurrent capacity ablation"),
                         ("weighted_loss", "Class-weighted cross-entropy"),
                         ("posture_auxiliary", "Posture auxiliary supervision"),
                         ("context", "Exact temporal context"),
                         ("reset", "State-reset intervention"),
                         ("cache_windows", "Transformer cache truncation"),
                         ("occlusion", "Occlusion-state intervention")):
        rows = [r for r in result["quality"] if r["suite"] == suite]
        table(title, ["Model", "Params", "Protocol", "Macro-F1", "Edit", "F1@50"],
              [[r["family"], r["parameters"],
                json.dumps({**r["protocol"], **({"oracle": r["oracle_reset_seconds"]}
                           if r["oracle_reset_seconds"] is not None else {})}),
                r["macro_f1"], r["edit"], r["segment_f1_50"]] for r in rows])
    paragraph("Context and reset interpretation",
              "Exact rolling replay initializes a fresh state for each trailing window; its compute cost "
              "includes reprocessing that window. Periodic reset partitions history into intervals and is "
              "not an exact rolling context. Transformer cache truncation bounds retained keys/values but "
              "hidden activations can encode older history. Full-history Transformer removes the normal "
              "300-step cache bound. Normal recurrent state remains fixed in size. Occlusion resets triggered "
              "by ground-truth visibility are oracle diagnostics and cannot establish production detector behavior.")
    for family in sorted({r["family"] for r in main}):
        row = next(r for r in main if r["family"] == family)
        table(f"Per-class test quality: {family}", ["Action", "Test support", "F1 (%)"],
              [[name, support, score] for name, support, score in
               zip(row["label_names"], row["per_class_support"], row["per_class_f1"])])
    for suite in ("main", "occlusion"):
        members = result["analyses"].get(suite, [])
        if members:
            table(f"Boundary diagnostics: {suite}", ["Evaluation", "Boundary F1", "Directed F1", "Transitions"],
                  [[str(Path(v["source"]).resolve().relative_to(root)),
                    v["boundary_f1"], v["directed_boundary_f1"], sum(t["count"] for t in v["transitions"])]
                   for v in members])
            grouped_analysis = defaultdict(list)
            for value in members:
                parts = Path(value["source"]).resolve().relative_to(root).parts
                grouped_analysis[(parts[1], parts[-2])].append(value)
            tail_rows, occlusion_rows, recovery_rows, transition_rows = [], [], [], []
            for (family, condition), values in grouped_analysis.items():
                directed = defaultdict(list)
                for value in values:
                    for transition in value["transitions"]:
                        directed[(transition["from"], transition["to"])].append(transition)
                ranked = sorted(directed.items(), key=lambda item: -np.mean([v["missed"] for v in item[1]]))
                for (source, destination), transitions in ranked[:10]:
                    delays = [delay for v in transitions for delay in v["delays"]]
                    transition_rows.append([family, condition, source + " → " + destination,
                                            transitions[0]["count"], average([v["missed"] for v in transitions]),
                                            average([v["early"] for v in transitions]),
                                            average([v["late"] for v in transitions]),
                                            float(np.mean(delays)) if delays else None,
                                            float(np.mean(np.abs(delays))) if delays else None])
                for group in ("frequent", "medium", "rare"):
                    if group not in values[0]["long_tail"]:
                        continue
                    macro = [v["long_tail"][group]["macro_f1"] for v in values
                             if v["long_tail"][group]["macro_f1"] is not None]
                    tail_rows.append([family, condition, group, len(values[0]["long_tail"][group]["classes"]),
                                      average(macro) if macro else None,
                                      average([v["long_tail"][group]["segment_f1_50"] for v in values])])
                for bucket in ("short", "medium", "long"):
                    phases = []
                    for phase in ("before", "immediate", "later"):
                        phase_values = [v["occlusion_phases"][bucket][phase] for v in values]
                        supported = [v["macro_f1_present"] for v in phase_values if sum(v["per_class_support"]) > 0]
                        phases.append(average(supported) if supported else None)
                    occlusion_rows.append([family, condition, bucket, *phases])
                    rates, conditional_means, eligible_count = [], [], 0
                    for value in values:
                        eligible = [e for e in value["occlusion_events"]
                                    if e["bucket"] == bucket and e["visible_reappearance"]]
                        matched = [e["recovery_seconds"] for e in eligible if e["recovery_seconds"] is not None]
                        eligible_count = len(eligible)
                        if eligible:
                            rates.append(100 * len(matched) / len(eligible))
                        if matched:
                            conditional_means.append(float(np.mean(matched)))
                    recovery_rows.append([family, condition, bucket, eligible_count,
                                          average(rates) if rates else None,
                                          average(conditional_means) if conditional_means else None])
            table(f"Training-frequency long-tail groups: {suite}",
                  ["Model", "Condition", "Group", "Classes", "Macro-F1", "F1@50"], tail_rows)
            table(f"Occlusion phases: {suite} (present-class macro-F1 %)",
                  ["Model", "Condition", "Duration", "Before", "Immediate", "Later"], occlusion_rows)
            table(f"Occlusion recovery: {suite}",
                  ["Model", "Condition", "Duration", "Eligible events/seed", "Recovered %", "Conditional seconds"],
                  recovery_rows)
            if suite == "main":
                table("Directed transition errors: top ten by missed boundaries per model",
                      ["Model", "Condition", "Transition", "GT/seed", "Missed", "Early", "Late",
                       "Matched signed s", "Matched absolute s"], transition_rows)
                paragraph("Transition delays",
                          "Missed/early/late counts summarize seeds; ground-truth counts are per seed. "
                          "Signed and absolute delays pool matched prediction events across seeds within "
                          "the one-second boundary tolerance. Unmatched boundaries are reported as missed "
                          "and are excluded from conditional delay means, so a small delay alone cannot "
                          "establish good transition detection.")
    paragraph("Occlusion, rare classes and error review",
              "The archived analysis.json files contain before/immediate/later occlusion phase metrics, "
              "short/medium/long duration subsets, training-frequency long-tail groups and directed transition "
              "errors. Recovery requires one second of consecutive correct visible predictions within ten "
              "seconds; unmatched events are censored rather than counted as zero delay. Example timelines "
              "are qualitative selected cases, not independent evidence of an architecture-wide effect. "
              "Crowded crops, visual similarity and label ambiguity require inspection of original video; "
              "automatic error categories alone do not certify those explanations.")
    table("Measured training execution", ["Run", "Epochs", "Seconds", "Peak GPU MiB", "Best val macro-F1"],
          [[r["task"], r["epochs"], r["elapsed_seconds"],
            r["peak_gpu_bytes"] / 2**20 if r["peak_gpu_bytes"] is not None else None,
            r["best_validation_macro_f1"]] for r in result["training"]])
    scaling = defaultdict(list)
    for row in result["systems"]:
        if row["suite"] == "main" and row["stream_length"] == max(spec.get("stream_lengths", [10000])):
            key = (row["model"]["family"], "bounded/default stream", row["model"]["parameters"])
            scaling[key].append(row)
        elif (row["suite"] == "context" and row["model"]["family"] == "transformer"
              and row["protocol"].get("transformer_full_history")
              and row["stream_length"] == max(spec.get("stream_lengths", [10000]))):
            key = ("transformer", "full-history stream", row["model"]["parameters"])
            scaling[key].append(row)
    table("Long-stream systems summary (mean ± SD across seeds)",
          ["Model", "Protocol", "Params", "State MiB", "Mean latency ms", "P95 latency ms", "FPS"],
          [[family, mode, params, average([r["state_bytes"] / 2**20 for r in values]),
            average([r["mean_latency_ms"] for r in values]), average([r["p95_latency_ms"] for r in values]),
            average([r["fps"] for r in values])] for (family, mode, params), values in scaling.items()])
    table("A100 temporal-head streaming measurements", ["Suite/model/seed", "Params", "Steps", "Protocol", "State KiB", "Mean ms", "P95 ms", "FPS"],
          [["/".join(r["task"].split("/")[:3]), r["model"]["parameters"], r["stream_length"],
            json.dumps(r["protocol"]), r["state_bytes"] / 1024, r["mean_latency_ms"],
            r["p95_latency_ms"], r["fps"]] for r in result["systems"]])
    table("Decoded encoder + temporal head on A100", ["Model", "Bird obs/s", "Sampled frames/s", "ms/bird observation"],
          [[r["model"]["family"], r["bird_observations_per_second"],
            r["sampled_video_frames_per_second"], r["full_mean_ms_per_bird_observation"]]
           for r in result["live"]])
    table("Decoded measurement track density", ["Model", "Selected fragments", "Mean birds/frame", "Peak birds/frame", "Peak states"],
          [[r["model"]["family"], r.get("selected_sequence_count"),
            r.get("mean_observations_per_sampled_frame"), r.get("peak_observations_per_sampled_frame"),
            r.get("peak_concurrent_temporal_tracks")] for r in result["live"]])
    table("Decoded numerical comparison to common-cache inference", ["Model", "Sequence", "Max probability error", "Decision agreement %", "Numerical gate"],
          [[comparison["task"].split("/")[1], row["sequence_id"],
            f"{row['max_probability_error']:.7g}", 100 * row["label_agreement"], row["passes_tolerance"]]
           for comparison in result.get("comparisons", []) for row in comparison["sequences"]])
    paragraph("Systems scope",
              "Temporal-head benchmarks use real extracted features. Decoded measurements include video "
              "decode, crop encoding, temporal state management and output I/O on one predeclared test-containing "
              "video and seed 0, using only its selected test-track subset. Bird observations per second "
              "differ from camera frames per second; these results do not measure every bird in a crowded camera. A100 "
              "measurements do not predict Orin Nano speed, RAM, power or energy. Portable PyTorch recurrent "
              "step timing is labelled independently from optimized training scans. Missing power values stay "
              "unmeasured. The full decoded numerical gate uses probability tolerance 0.001 and reports "
              "decision agreement separately; a near-tie can change argmax within numerical tolerance. "
              "The bounded deployment golden samples require both tolerance and identical decisions. "
              "No Jetson real-time claim is made.")
    if tracking and (tracking / "research_proof.json").exists():
        proof = read_json(tracking / "research_proof.json")
        if proof["status"] != "completed":
            raise ValueError("Tracking proof is not complete")
        for tracker, metrics in proof["metrics"].items():
            directory = tracking / "trackers" / "BROILER-test" / tracker
            for filename, hash_key in (("pedestrian_summary.txt", "summary_sha256"),
                                       ("pedestrian_detailed.csv", "detailed_sha256")):
                if digest(directory / filename) != metrics[hash_key]:
                    raise ValueError(f"Tracking summary checksum mismatch: {tracker}/{filename}")
        result["tracking"] = proof
        paragraph("Fixed-detection tracking diagnostic",
                  "ByteTrack and OC-SORT use identical ground-truth box detections at native 25 FPS across "
                  "the 102 released videos. HOTA, IDF1 and MOTA therefore assess association with oracle "
                  "detections; they are not realistic end-to-end detector performance. Invalid/out-of-bounds "
                  "boxes and ambiguous duplicate frame/track keys are logged explicitly. The pinned legacy "
                  "tracking environment is isolated from the CUDA 13 TAS environment. Full measured TrackEval "
                  "outputs and acquisition/result hashes accompany research_proof.json.")
        table("Native-FPS oracle association (%)", ["Tracker", "HOTA", "IDF1", "MOTA", "ID switches", "CPU loop FPS"],
              [[tracker, v["HOTA"], v["IDF1"], v["MOTA"], int(v["IDSW"]), v["association_frames_per_second"]]
               for tracker, v in proof["metrics"].items()])
        paragraph("Tracking provenance and limits",
                  f"{proof['sequence_count']} videos, {proof['native_frames_per_tracker']} native frames per tracker, "
                  f"{proof['gt_rows']} valid GT box rows. CPU association-loop throughput excludes detector compute. "
                  f"Proof SHA256: {digest(tracking / 'research_proof.json')}. Nearly perfect MOTA with many identity "
                  "switches illustrates why identity-sensitive HOTA/IDF1 remain necessary. Tracker ranking in "
                  "this oracle experiment does not establish ranking with noisy learned detections.")
    if operations:
        manifest = read_json(operations / "operations_manifest.json")
        checked_artifacts(operations, manifest, result)
        counts = read_json(operations / "operation_counts.json")
        if (counts["research_contract_hash"] != result["contract_hash"] or
                counts["feature_contract_hash"] != result["provenance"]["feature_contract_hash"] or
                len(counts["rows"]) != manifest["rows"]):
            raise ValueError("Operation counts differ from their verified manifest")
        result["operations"] = {"manifest_sha256": digest(operations / "operations_manifest.json"), **counts}
        paragraph("Partial arithmetic counts", counts["coverage_note"] +
                  " These are CPU arithmetic counts for the portable current-observation update, "
                  "not measured hardware FLOPs or CPU/GPU speed. Encoder operations are excluded.")
        table("Counted temporal-head arithmetic per observation", ["Model", "History", "Protocol", "Params", "State KiB", "Partial FLOPs"],
              [[r["family"], r["history_before_current"], r["protocol"], r["parameters"],
                r["state_bytes"] / 1024, r["partial_flops_per_observation"]] for r in counts["rows"]])
    if review:
        reviewed = read_json(review / "review_manifest.json")
        checked_artifacts(review, reviewed, result)
        result["error_review"] = {"manifest_sha256": digest(review / "review_manifest.json"), **reviewed}
        inspected = {}
        if notes:
            interpretation = read_json(notes)
            inspected = checked_review_notes(interpretation, reviewed,
                                              digest(review / "review_manifest.json"), result)
            result["interpretation"] = {"source_sha256": digest(notes), "notes": interpretation}
            for title, content in interpretation["interpretation"].items():
                paragraph(title.replace("_", " ").capitalize(), content)
        paragraph("Decoded qualitative cases",
                  "The following cases were selected deterministically after final evaluation for error "
                  "analysis. Their native indices, crop validity, original context and aligned predictions "
                  "are archived with checksums. They do not select checkpoints or tune experimental controls. "
                  "Visual causal explanations are researcher interpretations rather than automatic labels.")
        for case in reviewed["cases"]:
            relative = case["images"]["evidence_sheet"]
            sections.append(("image", "Error review: " + relative, review / relative))
            if case["case_id"] in inspected:
                entry = inspected[case["case_id"]]
                paragraph("Error review: " + case["case_id"] + " observations",
                          entry["inspection_scope"] + "\n" + "\n".join(entry["observations"]))
    elif notes:
        raise ValueError("Researcher notes require their checksummed review evidence")
    paragraph("Remaining work and claim limits",
              "TODO: Orin Nano correctness comparison, latency distributions, long-stream state/memory "
              "stability and measured power/energy. The user explicitly deferred this work. Sampling-rate "
              "matrices, alternative encoders, encoder fine-tuning, transfer datasets and recurrent-state "
              "PCA/UMAP remain declared optional extensions. Without Jetson evidence, this report supports "
              "GPU segmentation and streaming-state conclusions, not the complete embedded-device claim "
              "proposed in the original minimum-paper plan.")
    paragraph("Reproducibility", f"Frozen protocol hash: {result['contract_hash']}. "
              f"Feature cache: {result['provenance']['features']}. Resolved configurations, source hashes, "
              "checksummed completion receipts, checkpoints, per-frame probabilities, analyses and logs "
              "are retained in the research output directory. TensorBoard events and GPU hardware samples "
              "are retained under artifacts/research/tensorboard. Sources: Big Broiler release, "
              "DINOv2, state-spaces/mamba, NVlabs/GatedDeltaNet, flash-linear-attention, ByteTrack, "
              "OC-SORT and TrackEval; pinned revisions/licenses are recorded in the acquisition artifacts.")
    main_training = [row for row in result["training"] if row["task"].startswith("main/")]
    if main_training:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        families = sorted({row["family"] for row in main_training})
        colors = dict(zip(families, plt.get_cmap("tab10").colors))
        labelled = set()
        for row in main_training:
            history = read_json(Path(row["source"]) / "history.json")
            epochs = [entry["epoch"] + 1 for entry in history]
            label = row["family"] if row["family"] not in labelled else None
            axes[0].plot(epochs, [entry["train_ce_per_frame"] for entry in history],
                         color=colors[row["family"]], alpha=.7, label=label)
            axes[1].plot(epochs, [entry["validation"]["macro_f1"] for entry in history],
                         color=colors[row["family"]], alpha=.7, label=label)
            labelled.add(row["family"])
        axes[0].set(xlabel="Completed epoch", ylabel="Train CE / supervised observation")
        axes[1].set(xlabel="Completed epoch", ylabel="Validation macro-F1 (%)")
        axes[1].legend(fontsize=8)
        figure.suptitle("Main training traces: one line per seed; early-stopped lines end")
        figure.tight_layout()
        curve = output / "main_training_curves.png"
        figure.savefig(curve, dpi=200); plt.close(figure)
        sections.append(("image", "Main training and validation curves", curve))
    # Keep the report readable; the complete per-evaluation figure inventory remains archived.
    for path in sorted((root / "reports").glob("*/*.png")):
        if path.name.startswith("occlusion_recovery_"):
            continue
        if path.name.startswith("error_timeline_") and path.parent.name != "main":
            continue
        sections.append(("image", str(path.relative_to(root)), path))
    if (root / "audit").exists():
        for path in sorted((root / "audit").glob("*.png")):
            sections.append(("image", str(path.relative_to(root)), path))
    body = []
    supplementary = ("Per-class", "Boundary diagnostics", "Training-frequency", "Occlusion phases",
                     "Occlusion recovery", "Measured training execution", "A100 temporal-head streaming",
                     "Directed transition errors", "Error review:")
    with PdfPages(output / "report.pdf") as pdf, PdfPages(output / "appendix.pdf") as appendix:
        for kind, title, content in sections:
            target_pdf = appendix if title.startswith(supplementary) else pdf
            body.append(f"<h2>{html.escape(title)}</h2>")
            if kind == "image":
                encoded = base64.b64encode(content.read_bytes()).decode()
                body.append(f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(title)}">')
                fig, ax = plt.subplots(figsize=(11.7, 8.3))
                ax.imshow(plt.imread(content)); ax.axis("off"); ax.set_title(title)
                target_pdf.savefig(fig); plt.close(fig)
            elif kind == "text":
                body.append("<p>" + html.escape(content).replace("\n", "<br>") + "</p>")
                lines = [line for paragraph_ in content.splitlines() or [content]
                         for line in textwrap.wrap(paragraph_, 98) or [""]]
                for start in range(0, len(lines), 48):
                    fig = plt.figure(figsize=(8.3, 11.7))
                    fig.text(.08, .94, title, fontsize=15, weight="bold", va="top")
                    fig.text(.08, .88, "\n".join(lines[start:start + 48]), fontsize=10,
                             va="top", linespacing=1.5)
                    target_pdf.savefig(fig); plt.close(fig)
            else:
                headers, rows = content
                body.append("<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) +
                            "</tr></thead><tbody>" + "".join("<tr>" + "".join(
                                f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows) +
                            "</tbody></table>")
                pages, page, line_count = [], [], 0
                width = max(16, min(36, 210 // len(headers)))
                for row in rows:
                    wrapped = [textwrap.fill(cell, width) for cell in row]
                    height_lines = max(cell.count("\n") + 1 for cell in wrapped) + .5
                    if page and line_count + height_lines > 37:
                        pages.append(page); page, line_count = [], 0
                    page.append((wrapped, height_lines)); line_count += height_lines
                if page:
                    pages.append(page)
                for page in pages:
                    fig, ax = plt.subplots(figsize=(11.7, 8.3)); ax.axis("off")
                    ax.set_title(title, fontsize=14, pad=24)
                    drawn = ax.table(cellText=[row for row, _ in page],
                                     colLabels=[textwrap.fill(h, width) for h in headers],
                                     loc="upper center", cellLoc="left")
                    drawn.auto_set_font_size(False); drawn.set_fontsize(7)
                    for (r, c), cell in drawn.get_celld().items():
                        cell.set_height(.075 if r == 0 else .023 * page[r - 1][1])
                    target_pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    (output / "report.html").write_text("<!doctype html><html><meta charset='utf-8'>"
        "<title>Streaming broiler GPU research report</title><style>body{max-width:1100px;margin:40px auto;"
        "font:17px/1.6 system-ui;color:#18212b}h2{margin-top:2em}table{border-collapse:collapse;"
        "font-size:13px;width:100%}td,th{border-bottom:1px solid #ddd;text-align:left;padding:8px}"
        "th{background:#edf2f5}img{width:100%;height:auto}p{white-space:normal}</style><body>" +
        "\n".join(body) + "</body></html>")
    write_json(output / "report_data.json", result)
    write_json(output / "report_manifest.json", {
        "research_contract_hash": result["contract_hash"],
        "feature_contract_hash": result["provenance"]["feature_contract_hash"],
        "complete": result["complete"], "verified_tasks": result["verified_tasks"],
        "total_tasks": result["total_tasks"], "generator_sha256": digest(__file__),
        "review_manifest_sha256": result.get("error_review", {}).get("manifest_sha256"),
        "operations_manifest_sha256": result.get("operations", {}).get("manifest_sha256"),
        "notes_sha256": result.get("interpretation", {}).get("source_sha256"),
        "files_sha256": {path.name: digest(path) for path in sorted(output.iterdir())
                         if path.is_file() and path.name != "report_manifest.json"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tracking", type=Path)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--review", type=Path, help="Checksummed decoded error-review directory")
    parser.add_argument("--operations", type=Path, help="Checksummed partial arithmetic-count directory")
    parser.add_argument("--partial", action="store_true", help="Label unfinished cells as pending")
    args = parser.parse_args()
    if not args.partial:
        if not args.review or not args.notes:
            parser.error("Final report also requires --review and --notes for decoded researcher error analysis")
        if not args.tracking or not (args.tracking / "research_proof.json").is_file():
            parser.error("Final report requires the completed fixed-detection tracking proof")
        if not args.operations:
            parser.error("Final report requires --operations for the measured partial arithmetic counts")
    result = collect(args.root, args.partial)
    render(result, args.root, args.output, args.tracking, args.notes, args.review, args.operations)
    print(json.dumps({"complete": result["complete"], "verified_tasks": result["verified_tasks"],
                      "report": str((args.output / "report.pdf").resolve())}))


if __name__ == "__main__":
    main()
