"""All commands are offline except the explicitly separate remote acquisition helper."""

import argparse
import json
import subprocess
from pathlib import Path

from poultry.common import load_config, read_json, resolve_device, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="poultry")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/data.json")
    p.add_argument("--labels", default="configs/labels.json")
    p.add_argument("--official-splits")
    p.add_argument("--groups-json")
    p.add_argument("--protocol", choices=["official", "group"])
    p.add_argument(
        "--annotations-only", action="store_true",
        help="Audit annotations before video acquisition; decoded alignment still needs validation",
    )
    p = commands.add_parser("audit")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--plots", action="store_true")
    p = commands.add_parser("extract")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--encoder", default="configs/encoders/dinov3.json")
    p.add_argument("--weights", required=True)
    p.add_argument("--raw-root")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resume", action="store_true",
                   help="Resume completed videos after verifying identical extraction inputs")
    p.add_argument("--device", default="cuda")
    p = commands.add_parser("train")
    p.add_argument("--features", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--resume")
    p.add_argument("--device", default="cuda")
    p = commands.add_parser("evaluate")
    p.add_argument("--features", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--protocol")
    p.add_argument("--backend", choices=["reference", "mamba_ssm", "fla"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--oracle-occlusion-reset-seconds", type=float)
    p.add_argument("--chunk-size", type=int,
                   help="Checked batched accuracy inference; deployment profiling remains frame-by-frame")
    p = commands.add_parser("analyze")
    p.add_argument("--evaluation", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config")
    p = commands.add_parser("benchmark")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[100, 1000, 10000])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--fps", type=float)
    p.add_argument("--protocol")
    p.add_argument(
        "--features", help="Optional cache: benchmark real features instead of random inputs"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", choices=["reference", "mamba_ssm", "fla"])
    p.add_argument("--hardware-label")
    p = commands.add_parser("infer-video")
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--encoder", default="configs/encoders/dinov3.json")
    p.add_argument("--weights", required=True)
    p.add_argument("--raw-root")
    p.add_argument("--video-stem")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--hardware-label")
    p = commands.add_parser("compare-predictions")
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tolerance", type=float, default=0.001)
    p = commands.add_parser("attach-power")
    p.add_argument("--profile", required=True)
    p.add_argument("--samples", required=True)
    p = commands.add_parser("sweep")
    p.add_argument("--config", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--device", default="cuda")
    p = commands.add_parser("report")
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p = commands.add_parser("doctor")
    p.add_argument("--data")
    p.add_argument("--checksums", action="store_true")
    p = commands.add_parser("check-kernels")
    p.add_argument(
        "--configs",
        nargs="+",
        default=["configs/models/mamba2_cuda.json", "configs/models/gated_delta_cuda.json"],
    )
    p.add_argument("--output", required=True)
    p = commands.add_parser("match-capacity")
    p.add_argument("--features", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--target-config", default="configs/models/transformer.json")
    p = commands.add_parser("tracking-export")
    p.add_argument("--raw-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--detections-root")
    p.add_argument("--frame-index-base", type=int, default=0)
    p = commands.add_parser("tracking-run")
    p.add_argument("--export", required=True)
    p.add_argument("--tracker", choices=["bytetrack", "ocsort"], required=True)
    p.add_argument("--repo", required=True)
    p.add_argument(
        "--python", required=True, help="Python executable in the isolated tracker environment"
    )
    p.add_argument("--config", default="configs/tracking.json")
    p.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    result = None
    if args.command == "prepare":
        from poultry.preprocessing.prepare import prepare

        config = load_config(args.config)
        if args.protocol:
            config["split"]["protocol"] = args.protocol
        result = prepare(
            args.raw_root,
            args.output,
            config,
            load_config(args.labels),
            args.official_splits,
            read_json(args.groups_json) if args.groups_json else None,
            require_videos=not args.annotations_only,
        )
        result = {"prepared_sequences": len(result["sequences"]), "output": args.output}
    elif args.command == "audit":
        from poultry.data.audit import audit

        value = audit(args.data, args.output, args.plots)
        result = {"usable_sequences": value["usable_sequences"], "output": args.output}
    elif args.command == "extract":
        from poultry.feature_extraction.extract import extract
        from poultry.data.store import load_manifest
        import os
        import time
        if Path(args.output).exists() and any(Path(args.output).iterdir()) and not args.resume:
            raise FileExistsError(f"Choose a fresh feature cache or --resume: {args.output}")
        prepared = load_manifest(args.data)
        total = sum(r["num_frames"] for r in prepared["sequences"])
        completed = {}
        started = time.perf_counter()
        writer = None
        central = os.environ.get("POULTRY_TENSORBOARD_DIR")
        if central:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(Path(central) / "_feature_extraction"), flush_secs=5)

        def observe(fields):
            current = fields["video"]
            fields = {**fields, "total_observations": total,
                      "completed_observations": sum(completed.values()) + fields["observations"],
                      "completed_videos": len(completed), "updated_at_unix": time.time(),
                      "total_seconds": time.perf_counter() - started}
            write_json(Path(args.output) / "status.json", fields)
            if writer:
                step = fields["completed_observations"]
                writer.add_scalar("extraction/observations_completed", step, step)
                writer.add_scalar("extraction/fraction_complete", step / total, step)
                writer.add_scalar("extraction/observations_per_second",
                                  step / max(fields["total_seconds"], 1e-9), step)
            if fields["phase"] in {"video_completed", "video_reused"}:
                completed[current] = fields["observations"]

        try:
            value = extract(
                args.data, args.output, load_config(args.encoder), args.weights,
                args.raw_root, resolve_device(args.device), args.batch_size,
                progress=observe, resume=args.resume,
            )
            write_json(Path(args.output) / "status.json", {
                "phase": "completed", "completed_observations": total,
                "total_observations": total, "completed_videos": len(completed),
                "total_seconds": time.perf_counter() - started,
                "updated_at_unix": time.time(),
            })
        except Exception as exc:
            write_json(Path(args.output) / "status.json", {
                "phase": "failed", "error": str(exc), "updated_at_unix": time.time(),
            })
            raise
        finally:
            if writer:
                writer.close()
        result = {"feature_sequences": len(value["sequences"]), "output": args.output}
    elif args.command == "train":
        from poultry.training.train import train

        result = {
            "best_checkpoint": str(
                train(
                    args.features,
                    args.output,
                    load_config(args.config),
                    resolve_device(args.device),
                    args.resume,
                )
            )
        }
    elif args.command == "evaluate":
        from poultry.evaluation.inference import evaluate_model, load_checkpoint

        model, checkpoint = load_checkpoint(
            args.checkpoint, resolve_device(args.device), args.backend
        )
        value = evaluate_model(
            model,
            args.features,
            args.split,
            read_json(args.protocol) if args.protocol else None,
            args.output,
            checkpoint,
            oracle_occlusion_reset_seconds=args.oracle_occlusion_reset_seconds,
            chunk_size=args.chunk_size,
        )
        result = {
            key: value["metrics"][key]
            for key in (
                "macro_f1",
                "accuracy",
                "edit",
                "segment_f1_10",
                "segment_f1_25",
                "segment_f1_50",
            )
        }
    elif args.command == "analyze":
        from poultry.evaluation.analysis import analyze

        value = analyze(
            args.evaluation, args.output, load_config(args.config) if args.config else None
        )
        result = {
            "boundary_f1": value["boundary_f1"],
            "occlusion_events": len(value["occlusion_events"]),
        }
    elif args.command == "benchmark":
        from poultry.deployment.benchmark import benchmark
        from poultry.evaluation.inference import load_checkpoint

        model, checkpoint = load_checkpoint(
            args.checkpoint, resolve_device(args.device), args.backend
        )
        pool = None
        if args.features:
            from poultry.data.store import load_manifest, load_sequence, verify_feature_contract

            manifest = load_manifest(args.features)
            if (
                verify_feature_contract(args.features, manifest)
                != checkpoint["feature_contract_hash"]
            ):
                raise ValueError("Benchmark feature contract mismatch")
            pool = load_sequence(args.features, manifest["sequences"][0], features=True)["features"]
        value = benchmark(
            model,
            checkpoint["input_dim"],
            args.fps or checkpoint["feature_contract"]["sample_fps"],
            args.lengths,
            args.output,
            read_json(args.protocol) if args.protocol else None,
            args.warmup,
            pool,
            args.hardware_label,
        )
        result = {"measurements": len(value["measurements"]), "output": args.output}
    elif args.command == "infer-video":
        from poultry.deployment.live import infer_video
        from poultry.evaluation.inference import load_checkpoint

        model, checkpoint = load_checkpoint(
            args.checkpoint, resolve_device(args.device), "reference"
        )
        value = infer_video(
            args.data,
            args.output,
            model,
            checkpoint,
            load_config(args.encoder),
            args.weights,
            args.raw_root,
            args.video_stem,
            args.hardware_label,
        )
        result = {
            "bird_observations_per_second": value["bird_observations_per_second"],
            "output": args.output,
        }
    elif args.command == "compare-predictions":
        from poultry.deployment.live import compare_predictions

        result = compare_predictions(args.reference, args.candidate, args.output, args.tolerance)
        if not result["passes"]:
            print(json.dumps(result, indent=2))
            raise SystemExit(1)
    elif args.command == "attach-power":
        from poultry.deployment.power import attach_power

        attach_power(args.profile, args.samples)
        result = {"updated_profile": args.profile}
    elif args.command == "sweep":
        from poultry.experiments import plan_experiments

        result = plan_experiments(
            args.config, args.features, args.output, args.execute, args.device
        )
        result = {
            "commands": len(result["commands"]),
            "executed": args.execute,
            "plan": str(Path(args.output) / "experiment_plan.json"),
        }
    elif args.command == "report":
        from poultry.evaluation.report import report

        result = {
            "quality_rows": len(report(args.root, args.output, args.plots, args.split)),
            "output": args.output,
        }
    elif args.command == "doctor":
        from poultry.deployment.checks import doctor

        result = doctor(args.data, args.checksums)
    elif args.command == "check-kernels":
        from poultry.deployment.checks import check_kernels

        result = check_kernels(args.configs, args.output)
    elif args.command == "match-capacity":
        from poultry.models.capacity import match_capacity

        result = match_capacity(args.features, args.output, args.target_config)
    elif args.command == "tracking-export":
        from poultry.tracking.export import export_tracking

        result = {
            "sequences": len(
                export_tracking(
                    args.raw_root, args.output, args.frame_index_base, args.detections_root
                )
            )
        }
    elif args.command == "tracking-run":
        root = Path(args.export)
        commands_to_run = []
        for row in read_json(root / "tracking_manifest.json")["sequences"]:
            stem = row["name"]
            command = [
                args.python,
                "scripts/run_tracker.py",
                "--tracker",
                args.tracker,
                "--repo",
                args.repo,
                "--detections",
                str(root / "detections" / f"{stem}.csv"),
                "--metadata",
                str(root / "detections" / f"{stem}.json"),
                "--config",
                args.config,
                "--output",
                str(root / "trackers" / "BROILER-test" / args.tracker / "data" / f"{stem}.txt"),
            ]
            commands_to_run.append(command)
        write_json(root / f"{args.tracker}_plan.json", commands_to_run)
        if args.execute:
            for command in commands_to_run:
                subprocess.run(command, check=True)
        result = {"tracker_commands": len(commands_to_run), "executed": args.execute}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
