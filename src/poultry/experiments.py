"""Materialize reviewable experiment commands before optional execution."""

import subprocess
import sys
from pathlib import Path

from poultry.common import load_config, merge, write_json


def plan_experiments(spec_path, features, output, execute=False, device="cuda"):
    spec = load_config(spec_path)
    output = Path(output)
    if (output / "experiment_plan.json").exists():
        raise FileExistsError("Select a fresh experiment destination")
    output.mkdir(parents=True, exist_ok=True)
    commands = [[sys.executable, "-m", "poultry", "doctor", "--data", str(features), "--checksums"]]
    for name, model_path in spec["models"].items():
        for seed in spec["seeds"]:
            run = output / name / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            if spec["kind"] == "train":
                config = merge(load_config(model_path), {"training": spec.get("training", {})})
                config["training"]["seed"] = seed
                config_path = run / "resolved_config.json"
                write_json(config_path, config)
                fit = run / "fit"
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "poultry",
                        "train",
                        "--features",
                        str(features),
                        "--config",
                        str(config_path),
                        "--output",
                        str(fit),
                        "--device",
                        device,
                    ]
                )
                checkpoint = fit / "best.pt"
            elif spec["kind"] == "evaluate":
                checkpoint = Path(spec["checkpoint_template"].format(model=name, seed=seed))
            else:
                raise ValueError("Experiment kind must be train or evaluate")
            for protocol in spec.get("protocols", [{"mode": "stream", "name": "stream"}]):
                protocol = dict(protocol)
                protocol_name = protocol.pop("name")
                oracle_reset = protocol.pop("oracle_occlusion_reset_seconds", None)
                if protocol["mode"] == "random_reset":
                    protocol["seed"] = seed
                protocol_file = run / f"protocol_{protocol_name}.json"
                write_json(protocol_file, protocol)
                evaluated = run / protocol_name / "evaluation"
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "poultry",
                        "evaluate",
                        "--features",
                        str(features),
                        "--checkpoint",
                        str(checkpoint),
                        "--split",
                        "test",
                        "--protocol",
                        str(protocol_file),
                        "--output",
                        str(evaluated),
                        "--device",
                        device,
                    ]
                )
                if oracle_reset is not None:
                    commands[-1] += ["--oracle-occlusion-reset-seconds", str(oracle_reset)]
                commands.append(
                    [
                        sys.executable,
                        "-m",
                        "poultry",
                        "analyze",
                        "--evaluation",
                        str(evaluated),
                        "--output",
                        str(run / protocol_name / "analysis"),
                    ]
                )
                if spec.get("benchmark", True):
                    commands.append(
                        [
                            sys.executable,
                            "-m",
                            "poultry",
                            "benchmark",
                            "--checkpoint",
                            str(checkpoint),
                            "--protocol",
                            str(protocol_file),
                            "--fps",
                            str(spec.get("sample_fps", 5)),
                            "--lengths",
                            *map(str, spec.get("stream_lengths", [100, 1000, 10000])),
                            "--output",
                            str(run / protocol_name / "benchmark"),
                            "--device",
                            device,
                        ]
                    )
    payload = {
        "spec": spec,
        "features": str(features),
        "commands": commands,
        "execution_requested": execute,
    }
    write_json(output / "experiment_plan.json", payload)
    if execute:
        for command in commands:
            print("Running: " + " ".join(command), flush=True)
            subprocess.run(command, check=True)
    return payload
