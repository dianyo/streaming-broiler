#!/usr/bin/env python3
"""Frozen, resumable research execution. Run with uv run python scripts/run_research.py."""
import argparse
import json
from pathlib import Path

from poultry.experiments import freeze_research, research_status, run_research


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--status", action="store_true")
    parser.add_argument("--spec", default="configs/experiments/research_core.json")
    parser.add_argument("--features")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data")
    parser.add_argument("--raw-root")
    parser.add_argument("--encoder")
    parser.add_argument("--weights")
    parser.add_argument("--stages", nargs="+")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--workers", type=int, default=1, help="Training subprocess limit (1–16); other stages remain serialized")
    args = parser.parse_args()
    if args.freeze:
        if not args.features:
            parser.error("--freeze requires --features")
        plan = freeze_research(args.spec, args.features, args.output, args.device,
                               Path(__file__).resolve().parents[1], args.data, args.raw_root,
                               args.encoder, args.weights)
        result = {"manifest": str(Path(args.output).resolve() / "research_manifest.json"),
                  "tasks": len(plan["tasks"]), "training_runs": len(plan["training_tasks"])}
    elif args.status:
        result = research_status(args.output)
    else:
        if args.max_tasks is not None and args.max_tasks < 1:
            parser.error("--max-tasks must be positive")
        result = run_research(args.output, args.stages, args.final_test, args.max_tasks, args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
