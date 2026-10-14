"""Validate and time accuracy batching separately from one-frame deployment timing."""
import argparse
import time

import numpy as np
import torch

from poultry.common import load_config, provenance, write_json
from poultry.evaluation.inference import check_chunked_equivalence, check_replay_equivalence, predict_sequence
from poultry.evaluation.metrics import TASMetrics
from poultry.models.temporal import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/environment/accuracy_chunk_parity.json")
    parser.add_argument("--frames", type=int, default=601)
    parser.add_argument("--input-dim", type=int, default=1280)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--replay-seconds", type=float)
    parser.add_argument("--optimized-recurrent", action="store_true")
    parser.add_argument("--contention-note", default="Diagnostic; GPU isolation was not established")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Accuracy parity check requires CUDA")
    torch.set_num_threads(1)
    rows = []
    for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
        torch.manual_seed(7)
        config = load_config(f"configs/models/{family}.json")["model"]
        if args.optimized_recurrent and family in {"mamba2", "gated_delta"}:
            config["backend"] = "mamba_ssm" if family == "mamba2" else "fla"
        model = build_model(config, args.input_dim, 7, 3).cuda().eval()
        arrays = {"features": np.random.default_rng(7).normal(
                      size=(args.frames, args.input_dim)).astype("float32"),
                  "timestamps": np.arange(args.frames) / 5,
                  "labels": np.random.default_rng(8).integers(0, 7, args.frames)}
        protocol = ({"mode": "replay_window", "seconds": args.replay_seconds}
                    if args.replay_seconds else {"mode": "stream"})
        parity = (check_replay_equivalence(model, arrays, args.chunk_size,
                                          int(np.ceil(args.replay_seconds * 5)), every_frame=True)
                  if args.replay_seconds else
                  check_chunked_equivalence(model, arrays["features"], args.chunk_size))
        durations, predictions = {}, {}
        batched_path = ("independent_replay_window_batches" if args.replay_seconds
                        else "causal_stateful_chunks")
        for path, size in (("per_frame_step", None), (batched_path, args.chunk_size)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            predictions[path] = predict_sequence(model, arrays, 5, protocol, chunk_size=size,
                                                 validate_chunked=False)
            torch.cuda.synchronize()
            durations[path] = time.perf_counter() - start
        metrics = {}
        for path, output in predictions.items():
            metric = TASMetrics(7)
            metric.update(output["actions"].argmax(-1), arrays["labels"], "synthetic")
            metrics[path] = metric.compute()
        if metrics["per_frame_step"] != metrics[batched_path]:
            raise AssertionError(f"{family}: accuracy report metrics differ")
        for key in predictions["per_frame_step"]:
            np.testing.assert_allclose(predictions["per_frame_step"][key],
                                       predictions[batched_path][key],
                                       atol=2e-4, rtol=2e-4)
        row = {"family": family, "model": model.description(), "parity": parity,
               "frames": args.frames, "input_dim": args.input_dim,
               "chunk_size": args.chunk_size, "wall_seconds": durations,
               "protocol": protocol,
               "accuracy_evaluation_speedup": durations["per_frame_step"] /
                                              durations[batched_path],
               "report_metrics_equal": True, "deployment_timing": False}
        rows.append(row)
        print(row["family"], row["wall_seconds"], "accuracy speedup",
              row["accuracy_evaluation_speedup"], flush=True)
        write_json(args.output, {
            "purpose": "Synthetic CUDA accuracy batching diagnostic; not deployment latency",
            "data": "Generated features/labels and random untrained model weights",
            "contention_note": args.contention_note,
            "checks": rows, "provenance": provenance(),
        })


if __name__ == "__main__":
    main()
