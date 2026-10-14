"""Exact reset/oracle accuracy batching at real feature/default model widths."""
import argparse

import numpy as np
import torch

from poultry.common import load_config, provenance, write_json
from poultry.evaluation.inference import check_segmented_equivalence, predict_sequence
from poultry.evaluation.metrics import TASMetrics
from poultry.models.temporal import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=303)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--output", default="artifacts/environment/reset_accuracy_parity.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    arrays = {"features": np.random.default_rng(7).normal(size=(args.frames, 384)).astype("float32"),
              "timestamps": np.arange(args.frames) / 5,
              "labels": np.zeros(args.frames, dtype=int)}
    for start, end, label in ((4, 7, 5), (20, 23, 4), (50, 55, 4), (80, 90, 4),
                              (154, 156, 4), (290, args.frames, 4)):
        arrays["labels"][start:end] = label
    arrays["timestamps"][155:] += 1
    cases = [({"mode": "periodic_reset", "steps": 1}, None),
             *(({"mode": "periodic_reset", "seconds": seconds}, None) for seconds in (2, 8, 30)),
             *(({"mode": "random_reset", "probability": probability, "seed": seed}, None)
               for probability, seed in ((0, 0), (1, 0), (0.15, 0), (0.15, 123))),
             *(({"mode": "stream"}, seconds) for seconds in (0, 0.6, 1, 2)),
             ({"mode": "random_reset", "probability": 0.15, "seed": 123}, 1),
             ({"mode": "periodic_reset", "seconds": 2}, 1)]
    rows = []
    for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
        torch.manual_seed(7)
        config = load_config(f"configs/models/{family}.json")["model"]
        if family in {"mamba2", "gated_delta"}:
            config["backend"] = "mamba_ssm" if family == "mamba2" else "fla"
        model = build_model(config, 384, 7, 3).cuda().eval()
        selected = cases + ([({"mode": "cached_window", "seconds": 8}, None)]
                            if family == "transformer" else [])
        for protocol, threshold in selected:
            parity = check_segmented_equivalence(model, arrays, 5, protocol, "bird-GPU", args.chunk_size,
                                                 threshold, {4, 5})
            metrics = []
            for size in (None, args.chunk_size):
                predicted = predict_sequence(model, arrays, 5, protocol, "bird-GPU", threshold,
                                              [4, 5], chunk_size=size, validate_chunked=False)
                metric = TASMetrics(7)
                metric.update(predicted["actions"].argmax(-1), arrays["labels"], "synthetic")
                metrics.append(metric.compute())
            if metrics[0] != metrics[1]:
                raise AssertionError("Segmented/reset report metrics differ")
            row = {"family": family, "protocol": protocol, "oracle_seconds": threshold,
                   "parity": parity, "report_metrics_equal": True, "model": model.description(),
                   "passed": True, "deployment_timing": False}
            rows.append(row)
            print(family, protocol, threshold, "passed", flush=True)
            write_json(args.output, {"purpose": "Synthetic exact reset/oracle correctness diagnostic",
                                     "checks": rows, "provenance": provenance()})


if __name__ == "__main__":
    main()
