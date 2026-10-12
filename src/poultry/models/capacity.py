from pathlib import Path

from poultry.common import load_config, write_json
from poultry.data.store import load_manifest
from poultry.common import read_json
from poultry.models.temporal import build_model


def match_capacity(features, output, target_config):
    manifest = load_manifest(features)
    schema = read_json(Path(features) / "label_schema.json")
    input_dim, classes = (
        manifest["feature_contract"]["encoder"]["feature_dim"],
        len(schema["actions"]),
    )
    target = load_config(target_config)
    posture_classes = len(schema["postures"]) if target["training"].get("posture_weight", 0) else 0
    target_count = build_model(target["model"], input_dim, classes, posture_classes).description()[
        "parameters"
    ]
    output = Path(output)
    results = {}
    for family in ("tcn", "transformer", "mamba2", "gated_delta"):
        base = load_config(f"configs/models/{family}.json")
        best = None
        for layers in range(2, 9):
            for width in range(64, 257, 8):
                candidate = {**base["model"], "hidden_dim": width, "layers": layers}
                if family == "gated_delta":
                    candidate["heads"] = max(1, width // candidate["head_dim"])
                try:
                    count = build_model(
                        candidate, input_dim, classes, posture_classes
                    ).description()["parameters"]
                except ValueError:
                    continue
                difference = abs(count - target_count) / target_count
                score = difference + 0.001 * abs(layers - base["model"]["layers"])
                if best is None or score < best[0]:
                    best = (score, difference, candidate, count)
        if best[1] > 0.05:
            raise ValueError(f"Could not match {family} within 5%; extend capacity search range")
        base["model"], base["training"] = best[2], target["training"]
        write_json(output / f"{family}.json", base)
        results[family] = {"parameters": best[3], "relative_difference": best[1], "model": best[2]}
    report = {
        "input_dim": input_dim,
        "classes": classes,
        "target_parameters": target_count,
        "models": results,
        "note": "Depth changes also change TCN receptive field; recorded explicitly in model descriptions.",
    }
    write_json(output / "capacity_match.json", report)
    return report
