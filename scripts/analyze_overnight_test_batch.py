#!/usr/bin/env python3
"""Incrementally test declared sweep models as their seeds finish."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import analyze_overnight_sweep as posttrain  # noqa: E402
from poultry.common import digest, provenance, read_json, write_json  # noqa: E402


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--root", type=Path, default=PROJECT / "runs/overnight_capacity")
    value.add_argument("--output", type=Path)
    selection = value.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--names",
        nargs="+",
        help="Sweep model names; the saved set may grow monotonically on later invocations",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="Request every model declared by the frozen sweep plan",
    )
    value.add_argument("--seeds", type=int, nargs="+", help="Optional frozen seed subset")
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
        default=128,
        help="Independent sequences stacked per GPU forward pass",
    )
    value.add_argument(
        "--final-test",
        action="store_true",
        help="Acknowledge that model selection is frozen before held-out test inference",
    )
    return value


def requested_runs(plan, names, seeds=None):
    if len(names) != len(set(names)):
        raise ValueError("Finalist names must be unique")
    available = {run["name"] for run in plan["runs"]}
    missing = set(names) - available
    if missing:
        raise ValueError(f"Unknown sweep model names: {sorted(missing)}")
    seed_filter = set(seeds) if seeds is not None else None
    selected = [
        run
        for run in plan["runs"]
        if run["name"] in set(names)
        and (seed_filter is None or run["seed"] in seed_filter)
    ]
    if not selected:
        raise ValueError("No sweep runs match the requested finalist names/seeds")
    return selected


def all_model_names(plan):
    """Return every frozen model name once, retaining sweep-plan order."""
    return list(dict.fromkeys(run["name"] for run in plan["runs"]))


def freeze_batch_plan(path, identity):
    """Freeze settings while allowing only auditable additions to the requested run set."""
    if path.is_file():
        previous = read_json(path)
        previous_base = {
            key: value
            for key, value in previous.items()
            if key not in {
                "requested_runs",
                "driver_sha256",
                "analyzer_sha256",
                "selection_expansions",
            }
        }
        current_base = {
            key: value
            for key, value in identity.items()
            if key not in {
                "requested_runs",
                "driver_sha256",
                "analyzer_sha256",
                "selection_expansions",
            }
        }
        previous_runs = {
            (row["suite"], row["name"], row["seed"])
            for row in previous.get("requested_runs", [])
        }
        current_runs = {
            (row["suite"], row["name"], row["seed"])
            for row in identity["requested_runs"]
        }
        if previous_base != current_base or not previous_runs <= current_runs:
            raise ValueError(
                "Test models may only be added while the sweep plan and evaluation settings "
                f"remain unchanged; choose a fresh --output: {path.parent}"
            )
        updated = dict(identity)
        history = list(previous.get("selection_expansions", []))
        if previous_runs < current_runs:
            added = current_runs - previous_runs
            history.append(
                {
                    "expanded_at": datetime.now(timezone.utc).isoformat(),
                    "added_runs": [
                        row
                        for row in identity["requested_runs"]
                        if (row["suite"], row["name"], row["seed"]) in added
                    ],
                }
            )
        if history:
            updated["selection_expansions"] = history
        if previous != updated:
            write_json(path, updated)
        return
    if path.parent.exists() and any(path.parent.iterdir()):
        raise FileExistsError(f"Batch output has no matching frozen plan: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, identity)


def write_tables(output, plan_path, rows, class_rows, diagnostics, evaluations, pending):
    summary = posttrain.summarize(rows)
    posttrain.write_csv(output / "runs.csv", rows)
    posttrain.write_csv(output / "summary.csv", summary)
    posttrain.write_csv(output / "per_class.csv", class_rows)
    for filename, kind in (
        ("transitions.csv", "transitions"),
        ("error_sequences.csv", "errors"),
        ("occlusion_events.csv", "occlusions"),
        ("long_tail.csv", "long_tail"),
        ("occlusion_subsets.csv", "occlusion_subsets"),
    ):
        posttrain.write_csv(
            output / filename,
            diagnostics[kind],
            posttrain.DIAGNOSTIC_FIELDS[kind],
        )
    write_json(
        output / "summary.json",
        {
            "split": "test",
            "selection_only": False,
            "final_test_acknowledged": True,
            "incremental_batch": True,
            "sweep_plan": str(plan_path),
            "sweep_plan_sha256": digest(plan_path),
            "batch_plan": str(output / "batch_plan.json"),
            "batch_plan_sha256": digest(output / "batch_plan.json"),
            "runs": rows,
            "groups": summary,
            "pending_runs": pending,
            "provenance": provenance(),
        },
    )
    posttrain.write_plots(summary, evaluations, output)
    return summary


def run(args):
    if not args.final_test:
        raise ValueError("Batch test inference requires --final-test after finalists are frozen")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    if args.eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be positive")
    root = args.root.resolve()
    plan_path = root / "sweep_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"No frozen sweep plan: {plan_path}")
    plan = read_json(plan_path)
    names = all_model_names(plan) if args.all else args.names
    requested = requested_runs(plan, names, args.seeds)
    output = (args.output or root / "posttrain_test_batch").resolve()
    identity = {
        "sweep_plan_sha256": digest(plan_path),
        "split": "test",
        "device": args.device,
        "chunk_size": args.chunk_size,
        "eval_batch_size": args.eval_batch_size,
        "requested_runs": [
            {"name": row["name"], "seed": row["seed"], "suite": row["suite"]}
            for row in requested
        ],
        "driver_sha256": digest(__file__),
        "analyzer_sha256": digest(Path(posttrain.__file__)),
    }
    freeze_batch_plan(output / "batch_plan.json", identity)
    complete = [run for run in requested if posttrain._complete(run)]
    pending = [
        {"name": run["name"], "seed": run["seed"], "suite": run["suite"]}
        for run in requested
        if not posttrain._complete(run)
    ]
    if not complete:
        raise ValueError("None of the frozen finalist runs has completed training yet")

    rows, class_rows, evaluations = [], [], []
    diagnostics = defaultdict(list)
    for index, sweep_run in enumerate(complete, 1):
        run_directory = (
            output
            / "evaluations"
            / sweep_run["suite"]
            / sweep_run["name"]
            / f"seed{sweep_run['seed']}"
        )
        if (run_directory / "receipt.json").is_file():
            action = "cached test result"
        elif (run_directory / "evaluation/evaluation.json").is_file():
            action = "resume test analysis"
        else:
            action = "test inference"
        print(
            f"[{index}/{len(complete)}] {sweep_run['name']} seed {sweep_run['seed']} "
            f"{action}",
            flush=True,
        )
        evaluation_root, evaluation, analysis = posttrain.evaluate_run(
            plan,
            sweep_run,
            output,
            "test",
            args.device,
            args.chunk_size,
            args.eval_batch_size,
        )
        rows.append(posttrain.result_row(sweep_run, evaluation, analysis, evaluation_root))
        class_rows.extend(posttrain.per_class_rows(sweep_run, evaluation))
        for kind, values in posttrain.diagnostic_rows(sweep_run, analysis).items():
            diagnostics[kind].extend(values)
        evaluations.append((sweep_run, evaluation))
    summary = write_tables(
        output,
        plan_path,
        rows,
        class_rows,
        diagnostics,
        evaluations,
        pending,
    )
    result = {
        "output": str(output),
        "completed_runs": len(rows),
        "pending_runs": len(pending),
        "groups": len(summary),
        "split": "test",
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    return run(parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
