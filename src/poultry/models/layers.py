from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.weight


class CausalConv(nn.Module):
    """Vectorized causal conv with a differentiable, bounded left-context buffer."""

    def __init__(self, dim, kernel=3, dilation=1, depthwise=False):
        super().__init__()
        if kernel < 1 or dilation < 1:
            raise ValueError("kernel and dilation must be positive")
        self.history = (kernel - 1) * dilation
        self.conv = nn.Conv1d(dim, dim, kernel, dilation=dilation, groups=dim if depthwise else 1)

    def forward(self, x, state=None):
        past = x.new_zeros(x.shape[0], self.history, x.shape[-1]) if state is None else state
        joined = torch.cat((past, x), dim=1)
        y = self.conv(joined.transpose(1, 2)).transpose(1, 2)
        # clone releases large input storage even for a one-frame retained view.
        state = joined[:, -self.history :].clone() if self.history else joined[:, :0].clone()
        return y, state


def rotary(x, positions):
    dim = x.shape[-1]
    if dim % 2:
        raise ValueError("Rotary head dimension must be even")
    freq = torch.exp(
        -math.log(10000) * torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim
    )
    angles = positions.float()[:, None] * freq[None]
    cosine, sine = angles.cos()[None, None], angles.sin()[None, None]
    a, b = x.float()[..., 0::2], x.float()[..., 1::2]
    return (
        torch.stack((a * cosine - b * sine, a * sine + b * cosine), dim=-1).flatten(-2).to(x.dtype)
    )


class Attention(nn.Module):
    def __init__(self, dim, heads, max_context=None, dropout=0.0):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError("hidden_dim must be divisible by heads, with an even head dimension")
        if max_context is not None and max_context < 1:
            raise ValueError("max_context must be positive or null")
        self.heads, self.head_dim = heads, dim // heads
        self.max_context, self.dropout = max_context, dropout
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, state=None):
        batch, length, dim = x.shape
        state = state or {"k": None, "v": None, "position": 0}
        position = state["position"]
        q, k, v = (
            self.qkv(x)
            .view(batch, length, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        qpos = torch.arange(position, position + length, device=x.device)
        q, k = rotary(q, qpos), rotary(k, qpos)
        if state["k"] is not None:
            k = torch.cat((state["k"], k), dim=2)
            v = torch.cat((state["v"], v), dim=2)
        kpos = torch.arange(position + length - k.shape[2], position + length, device=x.device)
        mask = kpos[None, :] <= qpos[:, None]
        if self.max_context is not None:
            mask = mask & (kpos[None, :] > qpos[:, None] - self.max_context)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        keep = self.max_context if self.max_context is not None else k.shape[2]
        new_state = {
            "k": k[:, :, -keep:].clone(),
            "v": v[:, :, -keep:].clone(),
            "position": position + length,
        }
        return self.out(y.transpose(1, 2).reshape(batch, length, dim)), new_state


class TCNBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = CausalConv(dim, kernel, dilation)
        self.pointwise = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None):
        y, state = self.conv(self.norm(x), state)
        return x + self.dropout(self.pointwise(F.relu(y))), state


class SequenceBlock(nn.Module):
    def __init__(self, dim, mixer, dropout=0.0, ff_expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mixer = mixer
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_expand),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_expand, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None):
        y, state = self.mixer(self.norm(x), state)
        x = x + self.dropout(y)
        return x + self.dropout(self.ff(self.ff_norm(x))), state
