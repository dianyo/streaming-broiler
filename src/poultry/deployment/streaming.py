"""Per-track streaming state and explicitly named memory/context protocols."""

from __future__ import annotations

import math
import random
from collections import deque

import torch

from poultry.common import state_bytes


class StreamingPredictor:
    def __init__(self, model, sample_fps, protocol=None):
        self.model = model.eval()
        self.sample_fps = sample_fps
        self.protocol = protocol or {"mode": "stream"}
        self.mode = self.protocol.get("mode", "stream")
        if self.mode not in {
            "stream",
            "periodic_reset",
            "random_reset",
            "replay_window",
            "cached_window",
        }:
            raise ValueError(f"Unknown inference protocol {self.mode}")
        if self.mode == "cached_window" and model.family != "transformer":
            raise ValueError(
                "cached_window applies only to Transformer; use periodic_reset or replay_window"
            )
        # Each new engine starts from the declared architecture, even when a
        # previous cached-window/full-history engine reused and mutated this model.
        if model.family == "transformer":
            for block in model.blocks:
                block.mixer.max_context = model.config.get("max_context")
        self.window = self.protocol.get("seconds")
        if self.mode in {"periodic_reset", "replay_window", "cached_window"}:
            if self.mode == "periodic_reset" and "steps" in self.protocol:
                self.window = self.protocol["steps"]
                if not isinstance(self.window, int) or self.window < 1:
                    raise ValueError("Reset steps must be a positive integer")
            elif self.window is None or self.window <= 0:
                raise ValueError("This protocol needs positive seconds")
            else:
                self.window = max(1, math.ceil(self.window * sample_fps))
        if self.mode == "cached_window":
            for block in model.blocks:
                block.mixer.max_context = self.window
        if self.protocol.get("transformer_full_history") and model.family == "transformer":
            for block in model.blocks:
                block.mixer.max_context = None
        probability = self.protocol.get("probability", 0.01)
        if not 0 <= probability <= 1:
            raise ValueError("Reset probability must be in [0,1]")
        self.tracks = {}

    def reset(self, track=None):
        if track is None:
            self.tracks.clear()
        else:
            self.tracks.pop(track, None)

    @torch.inference_mode()
    def update(self, track, feature, timestamp, reset=False):
        if feature.ndim != 1 or not torch.isfinite(feature).all():
            raise ValueError("Streaming input must be one finite feature vector")
        if reset:
            self.reset(track)
        if track not in self.tracks:
            import hashlib

            stable = int(hashlib.sha256(str(track).encode()).hexdigest()[:8], 16)
            self.tracks[track] = {
                "state": None,
                "step": 0,
                "timestamp": None,
                "buffer": deque(maxlen=self.window if self.mode == "replay_window" else 1),
                "random": random.Random(self.protocol.get("seed", 0) + stable),
            }
        item = self.tracks[track]
        if item["timestamp"] is not None and timestamp <= item["timestamp"]:
            raise ValueError(
                "Timestamps must strictly increase within a track; reset at a sequence boundary"
            )
        if self.mode == "periodic_reset" and item["step"] % self.window == 0:
            item["state"] = None
        if self.mode == "random_reset" and item["random"].random() < self.protocol.get(
            "probability", 0.01
        ):
            item["state"] = None
        if self.mode == "replay_window":
            item["buffer"].append(feature.clone())
            result, item["state"] = self.model(
                torch.stack(list(item["buffer"]))[None], return_state=True
            )
            output = {key: value[0, -1] for key, value in result.items()}
        else:
            result, item["state"] = self.model.step(feature[None], item["state"])
            output = {key: value[0] for key, value in result.items()}
        item["step"] += 1
        item["timestamp"] = timestamp
        return output

    def memory_bytes(self):
        return sum(
            state_bytes(t["state"]) + state_bytes(list(t["buffer"])) for t in self.tracks.values()
        )
