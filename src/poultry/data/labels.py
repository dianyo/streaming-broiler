from __future__ import annotations

from collections import Counter

from poultry.common import IGNORE


def clean(value):
    value = str(value or "").strip()
    return "" if value.lower() in {"", "nan", "none", "null"} else value


def out_of_sight_ids(schema):
    if "out_of_sight_ids" in schema:
        return schema["out_of_sight_ids"]
    return [schema["out_of_sight_id"]] if schema.get("out_of_sight_id") is not None else []


class LabelPolicy:
    """Freeze full released categorical action strings; never pick an arbitrary action."""

    def __init__(self, config):
        self.config = config
        self.compound_counts = Counter()

    def canonical(self, raw):
        parts = sorted(
            set(
                self.config.get("aliases", {}).get(p.strip(), p.strip())
                for p in clean(raw).replace(";", ",").split(",")
                if p.strip()
            )
        )
        return ",".join(parts)

    def action(self, raw, posture=""):
        value = self.canonical(raw)
        if "," in value:
            self.compound_counts[value] += 1
            policy = self.config.get("compound_policy", "categorical")
            if policy == "error":
                raise ValueError(f"Compound action {value!r}: select an explicit compound policy.")
            if policy == "ignore":
                return ""
            if policy != "categorical":
                raise ValueError(f"Unknown compound policy: {policy}")
        if self.config["taxonomy"] == "full":
            return value
        if self.config["taxonomy"] != "reduced":
            raise ValueError("taxonomy must be full or reduced")
        if not value:
            return ""  # Missing supervision is not an Other label.
        mapped = self.config["reduced_action_map"].get(value)
        if mapped:
            return mapped
        if value == "Inactive":
            return self.config["reduced_posture_map"].get(self.canonical(posture), "Other")
        return "Other"

    @staticmethod
    def encode(value, names):
        return IGNORE if not value else names.index(value)
