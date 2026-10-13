"""Constrain installed Torch/CUDA packages without importing Torch or using a GPU."""

from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path


def stack_constraints(distributions):
    versions = {}
    for distribution in distributions:
        name = distribution.metadata["Name"].lower().replace("_", "-").replace(".", "-")
        if name in {"torch", "torchvision", "torchaudio"} or name.startswith(
            ("nvidia-", "triton", "pytorch-triton")
        ):
            versions[name] = distribution.version
    if "torch" not in versions:
        raise RuntimeError("Install the selected Torch wheel or use an NGC Torch image first")
    # Retain local version suffixes such as +cu132 and NGC build identifiers.
    return "".join(f"{name}=={version}\n" for name, version in sorted(versions.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    constraints = stack_constraints(importlib.metadata.distributions())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(constraints)


if __name__ == "__main__":
    main()
