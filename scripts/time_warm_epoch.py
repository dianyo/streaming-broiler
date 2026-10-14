#!/usr/bin/env python3
"""Continue the validation-only calibration for a warmed second epoch."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poultry.common import load_config, read_json, write_json
from poultry.training.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    measurements = []
    for path in sorted((args.calibration / "configs").glob("*.json")):
        config = load_config(path)
        config["training"]["epochs"] = 2
        family = config["model"]["family"]
        run = args.calibration / family
        train(args.calibration / "features", run, config, "cuda", run / "last.pt")
        history = read_json(run / "history.json")
        measurements.append({"family": family, "epoch": history[-1]})
        write_json(args.calibration / "warm_timing.json", {
            "role": "Validation-only runtime estimate after first-epoch kernel compilation",
            "frames": read_json(args.calibration / "timing.json")["frames"],
            "measurements": measurements,
            "concurrent_work": "Decoder extraction and synthetic GPU correctness diagnostics may overlap",
        })


if __name__ == "__main__":
    main()
