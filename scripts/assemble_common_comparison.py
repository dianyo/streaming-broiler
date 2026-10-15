#!/usr/bin/env python3
"""Assemble Frame plus the four current temporal models into common test tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from poultry.common import digest, provenance, read_json, write_json
from poultry.evaluation.analysis import analyze

import analyze_overnight_sweep as posttrain


PROJECT = Path(__file__).resolve().parents[1]
CURRENT_MODELS = (
    "tcn_current",
    "transformer_current",
    "mamba2_current",
    "gated_delta_current",
)
DIAGNOSTIC_TABLES = {
    "transitions.csv": "transitions",
    "error_sequences.csv": "errors",
    "occlusion_events.csv": "occlusions",
    "long_tail.csv": "long_tail",
    "occlusion_subsets.csv": "occlusion_subsets",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def selected_temporal_rows(path: Path) -> list[dict]:
    return [row for row in read_csv(path) if row.get("model") in CURRENT_MODELS]


def frame_run(frame_root: Path, evaluation: dict) -> dict:
    training = read_json(frame_root / "fit/run.json")
    model = training["model"]
    return {
        "name": "frame",
        "family": "frame",
        "suite": "frame_baseline",
        "seed": training["config"]["training"]["seed"],
        "temporal_stride": 1,
        "sample_fps": evaluation["sample_fps"],
        "parameters": model["parameters"],
        "one_step_state_bytes_batch1_fp32": model.get("state_bytes", 0),
    }


def temporal_evaluations(sweep_root: Path, posttrain_root: Path, plan: dict):
    selected = [run for run in plan["runs"] if run["name"] in CURRENT_MODELS]
    values = []
    for run in selected:
        path = (
            posttrain_root / "evaluations" / run["suite"] / run["name"]
            / f"seed{run['seed']}" / "evaluation/evaluation.json"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        values.append((run, read_json(path)))
    return values


def ensure_compatible(frame_evaluation: dict, temporal_evaluations_list) -> None:
    for run, evaluation in temporal_evaluations_list:
        for key in ("split", "split_hash", "feature_contract_hash", "dataset_version"):
            if evaluation.get(key) != frame_evaluation.get(key):
                raise ValueError(f"Frame and {run['name']}/seed{run['seed']} differ on {key}")
        if evaluation["label_schema"] != frame_evaluation["label_schema"]:
            raise ValueError(f"Frame and {run['name']}/seed{run['seed']} use different labels")


def assemble(args) -> dict:
    sweep_root = args.sweep_root.resolve()
    posttrain_root = args.posttrain_root.resolve()
    frame_root = args.frame_root.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh common-comparison output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    plan_path = sweep_root / "sweep_plan.json"
    plan = read_json(plan_path)
    frame_evaluation_root = frame_root / "test"
    frame_evaluation_path = frame_evaluation_root / "evaluation.json"
    if not frame_evaluation_path.is_file():
        raise FileNotFoundError(frame_evaluation_path)
    frame_evaluation = read_json(frame_evaluation_path)
    temporal_values = temporal_evaluations(sweep_root, posttrain_root, plan)
    ensure_compatible(frame_evaluation, temporal_values)

    frame_analysis_root = output / "frame_analysis"
    analyze(frame_evaluation_root, frame_analysis_root)
    frame_analysis = read_json(frame_analysis_root / "analysis.json")
    frame = frame_run(frame_root, frame_evaluation)
    frame_row = posttrain.result_row(
        frame, frame_evaluation, frame_analysis, frame_evaluation_root
    )

    temporal_rows = selected_temporal_rows(posttrain_root / "runs.csv")
    if len(temporal_rows) != 12:
        raise ValueError(f"Expected 12 current temporal rows, found {len(temporal_rows)}")
    run_rows = [frame_row, *temporal_rows]
    summary_rows = posttrain.summarize(run_rows)
    posttrain.write_csv(output / "runs.csv", run_rows)
    posttrain.write_csv(output / "summary.csv", summary_rows)

    per_class = posttrain.per_class_rows(frame, frame_evaluation)
    per_class.extend(selected_temporal_rows(posttrain_root / "per_class.csv"))
    posttrain.write_csv(output / "per_class.csv", per_class)

    frame_diagnostics = posttrain.diagnostic_rows(frame, frame_analysis)
    for filename, kind in DIAGNOSTIC_TABLES.items():
        rows = frame_diagnostics[kind]
        rows.extend(selected_temporal_rows(posttrain_root / filename))
        posttrain.write_csv(
            output / filename, rows, posttrain.DIAGNOSTIC_FIELDS[kind]
        )

    evaluations = [(frame, frame_evaluation), *temporal_values]
    posttrain.write_plots(summary_rows, evaluations, output)
    comparison_manifest = read_json(args.comparison_manifest)
    write_json(output / "qualitative_comparison.json", comparison_manifest)

    source_paths = [
        plan_path,
        frame_root / "fit/run.json",
        frame_evaluation_path,
        posttrain_root / "runs.csv",
        posttrain_root / "per_class.csv",
        *(posttrain_root / name for name in DIAGNOSTIC_TABLES),
    ]
    result = {
        "format_version": 1,
        "scope": "Frame seed 0 plus current TCN/Transformer/Mamba2/Gated Delta seeds 0,1,2",
        "split": "test",
        "selection_only": False,
        "frame_seed_count": 1,
        "temporal_seed_count_per_model": 3,
        "runs": run_rows,
        "groups": summary_rows,
        "qualitative_comparison": str(args.comparison_manifest.resolve()),
        "error_review": str(args.error_review.resolve()),
        "source_files_sha256": {str(path.resolve()): digest(path) for path in source_paths},
        "provenance": provenance(),
        "interpretation_note": (
            "Frame has one seed while temporal means and sample standard deviations use three seeds. "
            "The aligned qualitative review uses seed 0 for every model."
        ),
    }
    write_json(output / "summary.json", result)
    return {
        "output": str(output),
        "run_rows": len(run_rows),
        "summary_rows": len(summary_rows),
        "per_class_rows": len(per_class),
        "frame_analysis": str(frame_analysis_root / "analysis.json"),
    }


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--sweep-root", type=Path,
        default=PROJECT / "runs/overnight_capacity",
    )
    value.add_argument(
        "--posttrain-root", type=Path,
        default=PROJECT / "runs/overnight_capacity/posttrain_test_batch",
    )
    value.add_argument("--frame-root", type=Path, default=PROJECT / "runs/manual/frame")
    value.add_argument(
        "--comparison-manifest", type=Path,
        default=PROJECT / "artifacts/research/common_five_model_test_comparison.json",
    )
    value.add_argument(
        "--error-review", type=Path,
        default=PROJECT / "artifacts/research/error_review_30/review_manifest.json",
    )
    value.add_argument(
        "--output", type=Path,
        default=PROJECT / "artifacts/research/common_five_model_test",
    )
    return value


def main() -> int:
    result = assemble(parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
