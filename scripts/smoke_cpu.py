#!/usr/bin/env python3
"""Offline synthetic CPU smoke: preparation -> training -> streaming -> reports."""

import argparse
from pathlib import Path

from poultry.common import load_config, write_json
from poultry.data.audit import audit
from poultry.data.synthetic import synthetic_cache
from poultry.deployment.benchmark import benchmark
from poultry.evaluation.analysis import analyze
from poultry.evaluation.inference import evaluate_model, load_checkpoint
from poultry.evaluation.report import report
from poultry.training.train import train


def run(output):
    output = Path(output)
    cache = synthetic_cache(output)
    audit(cache, output / "audit")
    for family in ("frame", "tcn", "transformer", "mamba2", "gated_delta"):
        config = load_config("configs/base.json")
        config["model"] = {
            "family": family,
            "hidden_dim": 16,
            "layers": 1,
            "heads": 2,
            "head_dim": 8,
            "state_dim": 4,
            "conv_size": 3,
            "dropout": 0,
            "max_context": 8,
        }
        config["training"].update(
            epochs=2,
            patience=0,
            warmup_epochs=0,
            chunk_steps=8,
            learning_rate=0.01,
            posture_weight=0.2,
        )
        checkpoint_path = train(cache, output / family / "fit", config, "cpu")
        model, checkpoint = load_checkpoint(checkpoint_path)
        evaluate_model(
            model, cache, "test", output=output / family / "evaluation", checkpoint=checkpoint
        )
        analyze(output / family / "evaluation", output / family / "analysis")
        benchmark(model, 8, 5, [10, 50], output / family / "benchmark", warmup=2)
    report(output, output / "tables")
    write_json(
        output / "SMOKE_ONLY.json",
        {
            "purpose": "Synthetic CPU correctness smoke; not publishable research results",
            "families": 5,
        },
    )
    return cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/smoke_cpu")
    run(parser.parse_args().output)
