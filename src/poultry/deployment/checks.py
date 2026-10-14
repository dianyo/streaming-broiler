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


def _state_tensors(state, prefix=""):
    if torch.is_tensor(state):
        yield prefix, state
    elif isinstance(state, dict):
        for key, value in state.items():
            yield from _state_tensors(value, f"{prefix}.{key}")
    elif isinstance(state, (list, tuple)):
        for index, value in enumerate(state):
            yield from _state_tensors(value, f"{prefix}.{index}")


def _clone_state(state):
    if torch.is_tensor(state):
        return state.detach().clone().requires_grad_()
    if isinstance(state, dict):
        return {key: _clone_state(value) for key, value in state.items()}
    if isinstance(state, list):
        return [_clone_state(value) for value in state]
    return state


def check_kernels(model_configs, output):
    """Require kernel output, input/parameter/state-gradient and streaming parity."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Kernel parity validation requires a CUDA GPU with bf16 support")
    from poultry.common import load_config
    from poultry.evaluation.inference import _assert_state_close, check_chunked_equivalence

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
        cases = []
        for carried in (False, True):
            reference.zero_grad(set_to_none=True)
            optimized.zero_grad(set_to_none=True)
            initial = None
            if carried:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, initial = reference(torch.randn(2, 17, 16, device="cuda"), return_state=True)
            rs, os = _clone_state(initial), _clone_state(initial)
            ri, oi = rs, os
            x = torch.randn(2, 193, 16, device="cuda")
            rx, ox = x.clone().requires_grad_(), x.clone().requires_grad_()
            rout, oout = [], []
            cuts = (0, 65, 128, 193) if carried else (0, 193)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for start, end in zip(cuts[:-1], cuts[1:]):
                    r, rs = reference(rx[:, start:end], rs, return_state=True)
                    o, os = optimized(ox[:, start:end], os, return_state=True)
                    rout.append(r["actions"])
                    oout.append(o["actions"])
                r, o = torch.cat(rout, 1), torch.cat(oout, 1)
                torch.testing.assert_close(r, o, atol=0.03, rtol=0.03)
                _assert_state_close(os, rs, 0.03, 0.03)
                # Include final recurrent states in the objective to exercise d(final)/d(initial).
                rl = r.float().square().mean()
                ol = o.float().square().mean()
                for (_, rt), (_, ot) in zip(_state_tensors(rs), _state_tensors(os), strict=True):
                    rl = rl + 0.01 * rt.float().square().mean()
                    ol = ol + 0.01 * ot.float().square().mean()
                rl.backward()
                ol.backward()
            gradients = {}
            rp = dict(reference.named_parameters())
            op = dict(optimized.named_parameters())
            if rp.keys() != op.keys():
                raise AssertionError("Kernel changes parameter names")
            for name in rp:
                if (rp[name].grad is None) != (op[name].grad is None):
                    raise AssertionError(f"Kernel loses parameter gradient: {name}")
                if rp[name].grad is not None:
                    gradients[name] = (rp[name].grad, op[name].grad)
            gradients["input"] = (rx.grad, ox.grad)
            for (name, rt), (_, ot) in zip(_state_tensors(ri), _state_tensors(oi), strict=True):
                gradients[f"initial_state{name}"] = (rt.grad, ot.grad)
            max_gradient_error = 0.0
            for name, (rg, og) in gradients.items():
                if rg is None or og is None:
                    raise AssertionError(f"Missing gradient: {name}")
                torch.testing.assert_close(rg, og, atol=0.003, rtol=0.08,
                                           msg=lambda msg, name=name: name + ": " + msg)
                max_gradient_error = max(max_gradient_error, float((rg - og).abs().max()))
            # A training state produced under AMP must remain usable by fp32 one-frame inference.
            with torch.no_grad():
                frame = torch.randn(2, 16, device="cuda")
                sr, srs = reference.step(frame, rs)
                so, sos = optimized.step(frame, os)
                torch.testing.assert_close(sr["actions"], so["actions"], atol=0.03, rtol=0.03)
                _assert_state_close(sos, srs, 0.03, 0.03)
            cases.append({"carried_initial_state": carried, "chunks": list(zip(cuts[:-1], cuts[1:])),
                          "frames": 193, "max_output_error": float((r - o).detach().abs().max()),
                          "max_gradient_error": max_gradient_error,
                          "gradients_checked": len(gradients), "amp_to_fp32_step": True,
                          "final_state_checked": True, "passed": True})
            print(f"{family}: bf16 kernel parity carried={carried} passed", flush=True)
        fp32 = check_chunked_equivalence(optimized.eval(),
                                        np.random.default_rng(0).normal(size=(193, 16)), 65)
        reports.append({"family": family, "backend": backend, "cases": cases,
                        "training_scan": "mamba_chunk_scan_combined" if family == "mamba2"
                                         else "chunk_gated_delta_rule",
                        "fp32_accuracy_scan": "mamba_chunk_scan_combined" if family == "mamba2"
                                             else "fused_recurrent_gated_delta_rule",
                        "fp32_chunk_step_parity": fp32, "passed": True})
    payload = {"checks": reports, "provenance": provenance(),
               "precision": {"training_autocast": "bfloat16", "fp32_chunk_dot": "ieee",
                             "one_frame_stream": "float32_reference_recurrence"},
               "tolerances": {"output_atol": 0.03, "output_rtol": 0.03,
                              "gradient_atol": 0.003, "gradient_rtol": 0.08}}
    write_json(output, payload)
    return payload
