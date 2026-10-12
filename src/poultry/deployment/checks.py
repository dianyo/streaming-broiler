import importlib.util
from pathlib import Path

import numpy as np
import torch

from poultry.common import digest, provenance, read_json, write_json
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.models.temporal import build_model


def doctor(root=None, checksums=False):
    report = {
        "provenance": provenance(),
        "optional_packages": {
            m: importlib.util.find_spec(m) is not None
            for m in ("timm", "transformers", "cv2", "matplotlib", "scipy", "mamba_ssm", "fla")
        },
    }
    if root:
        root = Path(root)
        manifest = load_manifest(root)
        schema = read_json(root / "label_schema.json")
        sequences = manifest["sequences"]
        feature_cache = "feature_contract" in manifest
        if feature_cache:
            report["feature_contract_hash"] = verify_feature_contract(root, manifest)
        split_tracks = {}
        for row in sequences:
            track = row["track_key"]
            if track in split_tracks and split_tracks[track] != row["split"]:
                raise ValueError(f"Sequence fragments leak across splits: {track}")
            split_tracks[track] = row["split"]
            arrays = load_sequence(root, row, features=feature_cache)
            labels = arrays["labels"]
            if np.any((labels != -100) & ((labels < 0) | (labels >= len(schema["actions"])))):
                raise ValueError("Label outside frozen schema")
            if (
                feature_cache
                and arrays["features"].shape[1]
                != manifest["feature_contract"]["encoder"]["feature_dim"]
            ):
                raise ValueError("Incorrect feature dimension")
            if checksums:
                for key, checksum in (
                    ("sequence_file", "sequence_sha256"),
                    ("feature_file", "feature_sha256"),
                ):
                    if key in row and digest(root / row[key]) != row[checksum]:
                        raise ValueError(f"Corrupt artifact: {row[key]}")
        report["dataset"] = {
            "sequences": len(sequences),
            "checksums_verified": checksums,
            "split_protocol": manifest["split_definition"]["protocol"],
        }
    return report


def check_kernels(model_configs, output):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Kernel parity validation requires a CUDA GPU with bf16 support")
    from poultry.common import load_config

    reports = []
    for path in model_configs:
        config = load_config(path)["model"]
        family = config["family"]
        backend = "mamba_ssm" if family == "mamba2" else "fla" if family == "gated_delta" else None
        if backend is None:
            raise ValueError("Kernel checks apply to Mamba-2 and Gated DeltaNet")
        torch.manual_seed(0)
        reference = build_model({**config, "backend": "reference", "dropout": 0}, 16, 3).cuda()
        optimized = build_model({**config, "backend": backend, "dropout": 0}, 16, 3).cuda()
        optimized.load_state_dict(reference.state_dict())
        x = torch.randn(2, 65, 16, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = reference(x)["actions"]
            o = optimized(x)["actions"]
            torch.testing.assert_close(r, o, atol=0.03, rtol=0.03)
            r.float().square().mean().backward()
            o.float().square().mean().backward()
        max_gradient_error = 0.0
        for (rn, rp), (on, op) in zip(reference.named_parameters(), optimized.named_parameters()):
            if rp.grad is not None:
                torch.testing.assert_close(
                    rp.grad, op.grad, atol=0.003, rtol=0.08, msg=lambda msg: rn + ": " + msg
                )
                max_gradient_error = max(max_gradient_error, float((rp.grad - op.grad).abs().max()))
        reports.append(
            {
                "family": family,
                "backend": backend,
                "max_output_error": float((r - o).abs().max()),
                "max_gradient_error": max_gradient_error,
                "passed": True,
            }
        )
    payload = {
        "checks": reports,
        "provenance": provenance(),
        "tolerances": {
            "output_atol": 0.03,
            "output_rtol": 0.03,
            "gradient_atol": 0.003,
            "gradient_rtol": 0.08,
        },
    }
    write_json(output, payload)
    return payload
