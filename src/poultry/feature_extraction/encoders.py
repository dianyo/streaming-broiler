"""Frozen local-weight encoders. Loading an encoder never downloads weights or code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from poultry.common import digest, fingerprint


class FrozenEncoder(nn.Module):
    def __init__(self, config, weights, device="cpu"):
        super().__init__()
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Encoder weights must exist locally: {weights}. Use the remote download helper."
            )
        self.config = config
        backend = config["backend"]
        if backend == "timm":
            import timm

            self.model = timm.create_model(
                config["model"],
                pretrained=False,
                num_classes=config.get("checkpoint_num_classes", 1000),
            )
            if weights.suffix == ".safetensors":
                from safetensors.torch import load_file

                state = load_file(str(weights))
            else:
                state = torch.load(weights, map_location="cpu", weights_only=True)
            for key in ("state_dict", "model"):
                if key in state:
                    state = state[key]
                    break
            self.model.load_state_dict(state, strict=True)
            self.model.reset_classifier(0)
        elif backend == "huggingface":
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(
                str(weights), local_files_only=True, trust_remote_code=False
            )
        else:
            raise ValueError("encoder backend must be timm or huggingface")
        self.model.requires_grad_(False).eval().to(device)
        self.device = torch.device(device)
        self.register_buffer(
            "mean", torch.tensor(config["mean"], device=device)[None, :, None, None]
        )
        self.register_buffer("std", torch.tensor(config["std"], device=device)[None, :, None, None])
        weight_files = (
            [weights]
            if weights.is_file()
            else sorted(
                p
                for p in weights.rglob("*")
                if p.is_file()
                and not any(part.startswith(".") for part in p.relative_to(weights).parts)
            )
        )
        self.weight_fingerprint = fingerprint(
            {
                str(p.relative_to(weights) if weights.is_dir() else p.name): digest(p)
                for p in weight_files
            }
        )

    @torch.inference_mode()
    def forward(self, crops):
        if not crops:
            raise ValueError("No crops")
        size = self.config["input_size"]
        batch = []
        for crop in crops:
            image = (
                torch.from_numpy(np.ascontiguousarray(crop))
                .to(self.device, dtype=torch.float32)
                .permute(2, 0, 1)[None]
                / 255
            )
            image = F.interpolate(
                image, size=(size, size), mode="bilinear", align_corners=False, antialias=True
            )
            batch.append(image)
        images = (torch.cat(batch) - self.mean) / self.std
        if self.config["backend"] == "timm":
            features = self.model(images)
        else:
            result = self.model(pixel_values=images)
            features = (
                result.pooler_output
                if getattr(result, "pooler_output", None) is not None
                else result.last_hidden_state[:, 0]
            )
        if features.ndim != 2 or features.shape[1] != self.config["feature_dim"]:
            raise ValueError(
                f"Encoder output {tuple(features.shape)} disagrees with configured feature_dim"
            )
        return features.float()


def crop_rgb(frame, bbox, margin=0.2):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    left, top = max(0, int(np.floor((x1 - dx) * width))), max(0, int(np.floor((y1 - dy) * height)))
    right, bottom = (
        min(width, int(np.ceil((x2 + dx) * width))),
        min(height, int(np.ceil((y2 + dy) * height))),
    )
    if left >= right or top >= bottom:
        raise ValueError("Empty crop after clipping")
    return frame[top:bottom, left:right]
