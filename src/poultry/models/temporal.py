from __future__ import annotations

from torch import nn

from poultry.common import state_bytes
from poultry.models.layers import Attention, SequenceBlock, TCNBlock
from poultry.models.recurrent import GatedDeltaMixer, Mamba2Mixer


class TemporalClassifier(nn.Module):
    def __init__(self, config, input_dim, num_classes, num_postures=0):
        super().__init__()
        self.config = dict(config)
        self.family = config["family"]
        hidden = config.get("hidden_dim", 128)
        layers = config.get("layers", 4)
        if input_dim < 1 or num_classes < 1 or hidden < 1 or layers < 0:
            raise ValueError("Invalid model dimensions")
        dropout = config.get("dropout", 0.0)
        self.input = nn.Linear(input_dim, hidden)
        blocks = []
        if self.family == "frame":
            self.frame_mlp = nn.Sequential(
                nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)
            )
        elif self.family == "tcn":
            blocks = [
                TCNBlock(hidden, config.get("kernel_size", 3), 2**i, dropout) for i in range(layers)
            ]
        else:
            for _ in range(layers):
                if self.family == "transformer":
                    mixer = Attention(
                        hidden, config.get("heads", 4), config.get("max_context"), dropout
                    )
                elif self.family == "mamba2":
                    mixer = Mamba2Mixer(
                        hidden,
                        config.get("state_dim", 32),
                        config.get("head_dim", 32),
                        config.get("expand", 2),
                        config.get("conv_size", 4),
                        config.get("backend", "reference"),
                        config.get("chunk_size", 64),
                    )
                elif self.family == "gated_delta":
                    mixer = GatedDeltaMixer(
                        hidden,
                        config.get("heads", 4),
                        config.get("head_dim", 32),
                        config.get("value_expand", 2),
                        config.get("conv_size", 4),
                        config.get("backend", "reference"),
                    )
                else:
                    raise ValueError(f"Unknown temporal family: {self.family}")
                blocks.append(SequenceBlock(hidden, mixer, dropout, config.get("ff_expand", 2)))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(hidden)
        self.action_head = nn.Linear(hidden, num_classes)
        self.posture_head = nn.Linear(hidden, num_postures) if num_postures else None

    def forward(self, features, state=None, return_state=False):
        if features.ndim != 3 or features.shape[1] == 0:
            raise ValueError("Input must be nonempty [batch, time, feature_dim]")
        if state is not None and len(state) != len(self.blocks):
            raise ValueError("State does not match model layers")
        x = self.input(features)
        new_state = []
        if self.family == "frame":
            x = self.frame_mlp(x)
        for i, block in enumerate(self.blocks):
            x, block_state = block(x, None if state is None else state[i])
            new_state.append(block_state)
        x = self.norm(x)
        output = {"actions": self.action_head(x)}
        if self.posture_head is not None:
            output["postures"] = self.posture_head(x)
        return (output, new_state) if return_state else output

    def step(self, feature, state=None):
        if feature.ndim != 2:
            raise ValueError("A step consumes exactly one [batch, feature_dim] observation")
        output, state = self.forward(feature[:, None], state, return_state=True)
        return {key: value[:, 0] for key, value in output.items()}, state

    def description(self, state=None):
        return {
            "family": self.family,
            "config": self.config,
            "parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "state_bytes": state_bytes(state),
            "receptive_field_steps": 1
            + (self.config.get("kernel_size", 3) - 1) * (2 ** len(self.blocks) - 1)
            if self.family == "tcn"
            else None,
            "streaming_backend": "pytorch_reference_step"
            if self.family in {"mamba2", "gated_delta"}
            else "pytorch",
            "operations_per_step": None,
            "operations_note": "Measure with profiler on target hardware; no invented FLOP estimates.",
        }


def build_model(config, input_dim, num_classes, num_postures=0):
    return TemporalClassifier(config, input_dim, num_classes, num_postures)
