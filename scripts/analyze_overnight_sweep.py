#!/usr/bin/env python3
"""Run aligned post-training inference, error analysis, and optional visual review."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from poultry.common import digest, fingerprint, provenance, read_json, write_json  # noqa: E402
from poultry.evaluation.analysis import analyze  # noqa: E402
from poultry.evaluation.inference import evaluate_model, load_checkpoint  # noqa: E402

QUALITY_METRICS = (
    "accuracy",
    "macro_f1",
    "macro_f1_present",
    "edit",
    "segment_f1_10",
    "segment_f1_25",
    "segment_f1_50",
)
COMMON_DIAGNOSTIC_FIELDS = (
    "model",
    "family",
    "suite",
    "seed",
    "temporal_stride",
    "sample_fps",
)
DIAGNOSTIC_FIELDS = {
    "transitions": (*COMMON_DIAGNOSTIC_FIELDS, "from", "to", "count", "matched", "missed",
                    "mean_matched_delay_seconds", "early", "late", "matched_delays_seconds"),
    "errors": (*COMMON_DIAGNOSTIC_FIELDS, "sequence_id", "error_rate", "invalid_crops",
               "categories", "manual_review_needed"),
    "occlusions": (*COMMON_DIAGNOSTIC_FIELDS, "sequence_id", "start_index", "end_index",
                   "duration_seconds", "bucket", "recovery_seconds", "censored",
                   "visible_reappearance"),
    "long_tail": (*COMMON_DIAGNOSTIC_FIELDS, "frequency_group", "macro_f1",
                  "segment_f1_10", "segment_f1_25", "segment_f1_50", "classes"),
    "occlusion_subsets": (*COMMON_DIAGNOSTIC_FIELDS, "occlusion_subset", "accuracy",
                          "macro_f1", "macro_f1_present", "macro_policy", "edit",
                          "segment_f1_10", "segment_f1_25", "segment_f1_50"),
}


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--root", type=Path, default=PROJECT / "runs/overnight_capacity")
    value.add_argument("--output", type=Path)
    value.add_argument("--split", choices=("val", "test"), default="val")
    value.add_argument(
        "--final-test",
        action="store_true",
        help="Required acknowledgement for test inference after finalists are frozen",
    )
    value.add_argument("--names", nargs="+", help="Analyze only these frozen sweep model names")
    value.add_argument("--seeds", type=int, nargs="+", help="Analyze only these seeds")
    value.add_argument("--device", default="cuda")
    value.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Temporal frames per causal forward chunk within each sequence",
    )
    value.add_argument(
        "--eval-batch-size",
        type=int,
        help=(
            "Independent sequences stacked per GPU forward pass; defaults to 128 for a new "
            "output and retains the frozen value for an existing output"
        ),
    )
    value.add_argument(
        "--qualitative",
        nargs="+",
        help="Variant names for one aligned visual comparison (normally four families)",
    )
    value.add_argument("--qualitative-seed", type=int, default=0)
    value.add_argument("--raw-root", type=Path)
    value.add_argument("--cases-per-category", type=int, default=2, choices=(1, 2))
    value.add_argument("--window-seconds", type=float, default=12)
    return value


def _complete(run):
    fit = Path(run["fit"])
    required = ("best.pt", "last.pt", "history.json", "training_summary.json", "run.json")
    if not all((fit / name).is_file() for name in required):
        return False
    return read_json(fit / "training_summary.json").get("stop_reason") in {
        "early_stopping",
        "epochs_completed",
    }


def select_runs(plan, names=None, seeds=None, split="val", final_test=False):
    if split == "test" and not final_test:
        raise ValueError("Test inference requires --final-test after model choices are frozen")
    if split == "test" and not names:
        raise ValueError("Test inference requires explicit --names; do not test every candidate")
    requested = set(names or [])
    available = {run["name"] for run in plan["runs"]}
    missing = requested - available
    if missing:
        raise ValueError(f"Unknown sweep model names: {sorted(missing)}")
    seed_filter = set(seeds) if seeds is not None else None
    selected = [
        run
        for run in plan["runs"]
        if (not requested or run["name"] in requested)
        and (seed_filter is None or run["seed"] in seed_filter)
    ]
    if not selected:
        raise ValueError("No sweep runs match the requested names/seeds")
    complete = [run for run in selected if _complete(run)]
    incomplete = [f"{run['name']}/seed{run['seed']}" for run in selected if not _complete(run)]
    if incomplete and (names or seeds is not None):
        raise ValueError(f"Selected training runs are incomplete: {incomplete}")
    if not complete:
        raise ValueError("No completed training runs are available for post-training analysis")
    return complete


def _safe_component(value):
    value = str(value)
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError(f"Unsafe sweep name: {value!r}")
    return value


def _identity(plan, run, split, chunk_size, device, eval_batch_size=1):
    features = Path(run["features"])
    checkpoint = Path(run["fit"]) / "best.pt"
    return {
        "sweep_plan_hash": fingerprint(plan),
        "name": run["name"],
        "family": run["family"],
        "seed": run["seed"],
        "suite": run["suite"],
        "temporal_stride": run["temporal_stride"],
        "split": split,
        "chunk_size": chunk_size,
        "eval_batch_size": eval_batch_size,
        "device": device,
        "generator_sha256": digest(__file__),
        "analysis_sha256": digest(PROJECT / "src/poultry/evaluation/analysis.py"),
        "inference_sha256": digest(PROJECT / "src/poultry/evaluation/inference.py"),
        "features": str(features.resolve()),
        "feature_manifest_sha256": digest(features / "manifest.json"),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": digest(checkpoint),
    }


def _without_generator(identity):
    value = {key: item for key, item in identity.items() if key != "generator_sha256"}
    value.setdefault("eval_batch_size", 1)
    return value


def reconcile_posttrain_plan(path, identity, allow_growth=False):
    if not path.is_file():
        write_json(path, identity)
        return
    previous = read_json(path)
    if previous == identity:
        return
    previous_base = {
        key: value
        for key, value in previous.items()
        if key not in {"generator_sha256", "selected_runs"}
    }
    current_base = {
        key: value
        for key, value in identity.items()
        if key not in {"generator_sha256", "selected_runs"}
    }
    previous_base.setdefault("eval_batch_size", 1)
    current_base.setdefault("eval_batch_size", 1)
    previous_runs = {
        (run["suite"], run["name"], run["seed"])
        for run in previous.get("selected_runs", [])
    }
    current_runs = {
        (run["suite"], run["name"], run["seed"])
        for run in identity["selected_runs"]
    }
    selection_matches = previous_runs == current_runs or (
        allow_growth and previous_runs < current_runs
    )
    if previous_base == current_base and selection_matches:
        write_json(path, identity)
        return
    raise ValueError(f"Post-training selection changed; choose a fresh --output: {path.parent}")


def evaluate_run(plan, run, output, split, device, chunk_size, eval_batch_size=1):
    name = _safe_component(run["name"])
    directory = output / "evaluations" / _safe_component(run["suite"]) / name / f"seed{run['seed']}"
    evaluation_root = directory / "evaluation"
    analysis_root = directory / "analysis"
    receipt_path = directory / "receipt.json"
    identity = _identity(plan, run, split, chunk_size, device, eval_batch_size)
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        for key, path in (
            ("evaluation_sha256", evaluation_root / "evaluation.json"),
            ("analysis_sha256", analysis_root / "analysis.json"),
        ):
            if not path.is_file() or receipt.get(key) != digest(path):
                raise ValueError(f"Existing post-training artifact changed: {path}")
        previous_identity = receipt.get("identity", {})
        if previous_identity != identity:
            if _without_generator(previous_identity) != _without_generator(identity):
                raise ValueError(
                    f"Existing post-training result has a different identity: {directory}"
                )
            receipt["identity"] = identity
            write_json(receipt_path, receipt)
    else:
        if directory.exists() and any(directory.iterdir()):
            if not (evaluation_root / "evaluation.json").is_file():
                raise FileExistsError(
                    f"Incomplete post-training inference exists; preserve or move it first: {directory}"
                )
        else:
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint_path = Path(run["fit"]) / "best.pt"
            model, checkpoint = load_checkpoint(checkpoint_path, device)
            evaluate_model(
                model,
                run["features"],
                split,
                output=evaluation_root,
                checkpoint=checkpoint,
                chunk_size=chunk_size,
                sequence_batch_size=eval_batch_size,
            )
        analyze(evaluation_root, analysis_root)
        write_json(
            receipt_path,
            {
                "identity": identity,
                "evaluation_sha256": digest(evaluation_root / "evaluation.json"),
                "analysis_sha256": digest(analysis_root / "analysis.json"),
            },
        )
    return evaluation_root, read_json(evaluation_root / "evaluation.json"), read_json(
        analysis_root / "analysis.json"
    )


def result_row(run, evaluation, analysis, evaluation_root):
    metrics = evaluation["metrics"]
    events = analysis["occlusion_events"]
    recovered = [
        event["recovery_seconds"]
        for event in events
        if event["visible_reappearance"] and event["recovery_seconds"] is not None
    ]
    return {
        "model": run["name"],
        "family": run["family"],
        "suite": run["suite"],
        "seed": run["seed"],
        "temporal_stride": run["temporal_stride"],
        "sample_fps": run["sample_fps"],
        "parameters": run["parameters"],
        "one_step_state_bytes_batch1_fp32": run["one_step_state_bytes_batch1_fp32"],
        "split": evaluation["split"],
        **{metric: metrics[metric] for metric in QUALITY_METRICS},
        "boundary_f1": analysis["boundary_f1"],
        "directed_boundary_f1": analysis["directed_boundary_f1"],
        "occlusion_events": len(events),
        "visible_reappearances": sum(event["visible_reappearance"] for event in events),
        "recovered_reappearances": len(recovered),
        "mean_recovery_seconds_matched": float(np.mean(recovered)) if recovered else None,
        "evaluation": str(evaluation_root),
    }


def per_class_rows(run, evaluation):
    metrics = evaluation["metrics"]
    names = evaluation["label_schema"]["actions"]
    return [
        {
            "model": run["name"],
            "family": run["family"],
            "suite": run["suite"],
            "seed": run["seed"],
            "temporal_stride": run["temporal_stride"],
            "sample_fps": run["sample_fps"],
            "class": name,
            "support": metrics["per_class_support"][index],
            "precision": metrics["per_class_precision"][index],
            "recall": metrics["per_class_recall"][index],
            "f1": metrics["per_class_f1"][index],
        }
        for index, name in enumerate(names)
    ]


def diagnostic_rows(run, analysis):
    common = {
        "model": run["name"],
        "family": run["family"],
        "suite": run["suite"],
        "seed": run["seed"],
        "temporal_stride": run["temporal_stride"],
        "sample_fps": run["sample_fps"],
    }
    transitions = [
        {
            **common,
            **{key: value for key, value in row.items() if key != "delays"},
            "matched_delays_seconds": json.dumps(row["delays"]),
        }
        for row in analysis["transitions"]
    ]
    errors = [
        {
            **common,
            **{key: value for key, value in row.items() if key not in {"categories", "manual_review_needed"}},
            "categories": "|".join(row["categories"]),
            "manual_review_needed": "|".join(row["manual_review_needed"]),
        }
        for row in analysis["errors"]
    ]
    occlusions = [{**common, **row} for row in analysis["occlusion_events"]]
    long_tail = [
        {
            **common,
            "frequency_group": group,
            **{key: value for key, value in values.items() if key != "classes"},
            "classes": "|".join(values["classes"]),
        }
        for group, values in analysis["long_tail"].items()
    ]
    occlusion_subsets = [
        {
            **common,
            "occlusion_subset": subset,
            **{
                key: value
                for key, value in metrics.items()
                if not isinstance(value, (list, dict))
            },
        }
        for subset, metrics in analysis["occlusion_subsets"].items()
    ]
    return {
        "transitions": transitions,
        "errors": errors,
        "occlusions": occlusions,
        "long_tail": long_tail,
        "occlusion_subsets": occlusion_subsets,
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (
            row["model"],
            row["family"],
            row["suite"],
            row["temporal_stride"],
            row["sample_fps"],
            row["parameters"],
            row["one_step_state_bytes_batch1_fp32"],
            row["split"],
        )
        groups[key].append(row)
    result = []
    metrics = (*QUALITY_METRICS, "boundary_f1", "directed_boundary_f1")
    for key, members in sorted(groups.items()):
        row = dict(
            zip(
                (
                    "model",
                    "family",
                    "suite",
                    "temporal_stride",
                    "sample_fps",
                    "parameters",
                    "one_step_state_bytes_batch1_fp32",
                    "split",
                ),
                key,
            )
        )
        row["seeds"] = len(members)
        for metric in metrics:
            values = np.asarray([member[metric] for member in members], dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        result.append(row)
    return result


def write_csv(path, rows, fieldnames=None):
    if not rows and fieldnames is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames or rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_plots(summary, evaluations, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["model"] for row in summary]
    metrics = ("macro_f1", "edit", "segment_f1_50", "directed_boundary_f1")
    fig, axes = plt.subplots(2, 2, figsize=(max(11, len(labels) * 0.7), 8.5))
    for ax, metric in zip(axes.flat, metrics):
        means = [row[f"{metric}_mean"] for row in summary]
        errors = [row[f"{metric}_std"] or 0 for row in summary]
        ax.bar(range(len(labels)), means, yerr=errors, capsize=3)
        ax.set_title(metric.replace("_", " "))
        ax.set_ylabel("score (%)")
        ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=8)
    fig.suptitle(
        f"Post-training {summary[0]['split']} comparison; "
        "error bars are seed standard deviations"
    )
    fig.tight_layout()
    fig.savefig(output / "quality_comparison.png", dpi=180)
    plt.close(fig)

    grouped = defaultdict(list)
    for run, evaluation in evaluations:
        grouped[(run["suite"], run["name"])].append(
            np.asarray(evaluation["metrics"]["confusion"], dtype=float)
        )
    for (suite, name), matrices in grouped.items():
        confusion = np.mean(matrices, axis=0)
        confusion = np.divide(
            confusion,
            confusion.sum(1, keepdims=True),
            out=np.zeros_like(confusion),
            where=confusion.sum(1, keepdims=True) > 0,
        )
        names = next(
            evaluation["label_schema"]["actions"]
            for run, evaluation in evaluations
            if run["suite"] == suite and run["name"] == name
        )
        size = max(7, min(16, len(names) * 0.6))
        fig, ax = plt.subplots(figsize=(size, size))
        image = ax.imshow(confusion, vmin=0, vmax=1, cmap="magma")
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(names)), names, fontsize=6)
        ax.set(
            xlabel="Predicted",
            ylabel="Ground truth",
            title=f"{name}: mean row-normalized confusion",
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(output / f"confusion_{suite}_{name}.png", dpi=180)
        plt.close(fig)


def run(args):
    root = args.root.resolve()
    plan_path = root / "sweep_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"No frozen sweep plan: {plan_path}")
    plan = read_json(plan_path)
    output = (args.output or root / f"posttrain_{args.split}").resolve()
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    identity_path = output / "posttrain_plan.json"
    if args.eval_batch_size is None:
        eval_batch_size = (
            read_json(identity_path).get("eval_batch_size", 1)
            if identity_path.is_file()
            else 128
        )
    else:
        eval_batch_size = args.eval_batch_size
    if eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be positive")
    selected = select_runs(plan, args.names, args.seeds, args.split, args.final_test)
    analysis_identity = {
        "sweep_plan_sha256": digest(plan_path),
        "split": args.split,
        "device": args.device,
        "chunk_size": args.chunk_size,
        "eval_batch_size": eval_batch_size,
        "selected_runs": [
            {"name": run["name"], "seed": run["seed"], "suite": run["suite"]}
            for run in selected
        ],
        "generator_sha256": digest(__file__),
    }
    if not identity_path.is_file():
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                f"Post-training output has no matching frozen plan: {output}"
            )
        output.mkdir(parents=True, exist_ok=True)
    reconcile_posttrain_plan(
        identity_path,
        analysis_identity,
        allow_growth=args.split == "val" and args.names is None and args.seeds is None,
    )
    rows, class_rows, evaluations, locations = [], [], [], {}
    diagnostics = defaultdict(list)
    for index, sweep_run in enumerate(selected, 1):
        run_directory = (
            output
            / "evaluations"
            / sweep_run["suite"]
            / sweep_run["name"]
            / f"seed{sweep_run['seed']}"
        )
        if (run_directory / "receipt.json").is_file():
            action = f"cached {args.split} result"
        elif (run_directory / "evaluation/evaluation.json").is_file():
            action = f"resume {args.split} analysis"
        else:
            action = f"{args.split} inference"
        print(
            f"[{index}/{len(selected)}] {sweep_run['name']} seed {sweep_run['seed']} "
            f"{action}",
            flush=True,
        )
        evaluation_root, evaluation, analysis = evaluate_run(
            plan,
            sweep_run,
            output,
            args.split,
            args.device,
            args.chunk_size,
            eval_batch_size,
        )
        rows.append(result_row(sweep_run, evaluation, analysis, evaluation_root))
        class_rows.extend(per_class_rows(sweep_run, evaluation))
        for kind, values in diagnostic_rows(sweep_run, analysis).items():
            diagnostics[kind].extend(values)
        evaluations.append((sweep_run, evaluation))
        locations[(sweep_run["name"], sweep_run["seed"])] = evaluation_root
    summary = summarize(rows)
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_class.csv", class_rows)
    write_csv(
        output / "transitions.csv",
        diagnostics["transitions"],
        DIAGNOSTIC_FIELDS["transitions"],
    )
    write_csv(
        output / "error_sequences.csv",
        diagnostics["errors"],
        DIAGNOSTIC_FIELDS["errors"],
    )
    write_csv(
        output / "occlusion_events.csv",
        diagnostics["occlusions"],
        DIAGNOSTIC_FIELDS["occlusions"],
    )
    write_csv(
        output / "long_tail.csv",
        diagnostics["long_tail"],
        DIAGNOSTIC_FIELDS["long_tail"],
    )
    write_csv(
        output / "occlusion_subsets.csv",
        diagnostics["occlusion_subsets"],
        DIAGNOSTIC_FIELDS["occlusion_subsets"],
    )
    write_json(
        output / "summary.json",
        {
            "split": args.split,
            "selection_only": args.split == "val",
            "final_test_acknowledged": args.final_test,
            "sweep_plan": str(plan_path),
            "sweep_plan_sha256": digest(plan_path),
            "runs": rows,
            "groups": summary,
            "provenance": provenance(),
        },
    )
    write_plots(summary, evaluations, output)

    review_result = None
    if args.qualitative:
        if args.raw_root is None:
            raise ValueError("--raw-root is required with --qualitative")
        if len(args.qualitative) != len(set(args.qualitative)):
            raise ValueError("Qualitative variant names must be unique")
        choices = []
        for name in args.qualitative:
            matches = [
                run
                for run in selected
                if run["name"] == name and run["seed"] == args.qualitative_seed
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Need exactly one selected {name}/seed{args.qualitative_seed} run"
                )
            selected_run = matches[0]
            choices.append(
                {
                    "name": name,
                    "family": selected_run["family"],
                    "seed": selected_run["seed"],
                    "evaluation": str(locations[(name, selected_run["seed"])]),
                    "checkpoint": str(Path(selected_run["fit"]) / "best.pt"),
                    "features": str(Path(selected_run["features"]).resolve()),
                }
            )
        feature_paths = {choice.pop("features") for choice in choices}
        if len(feature_paths) != 1:
            raise ValueError(
                "An aligned qualitative comparison must use one temporal feature view; "
                "compare each stride separately"
            )
        specification = {"split": args.split, "models": choices}
        write_json(output / "qualitative_comparison.json", specification)
        from review_error_cases import review

        review_result = review(
            None,
            feature_paths.pop(),
            args.raw_root,
            output / "qualitative",
            args.cases_per_category,
            args.window_seconds,
            choices,
            args.split,
        )
    result = {
        "output": str(output),
        "runs": len(rows),
        "groups": len(summary),
        "split": args.split,
        "qualitative_cases": len(review_result["cases"]) if review_result else 0,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    return run(parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
