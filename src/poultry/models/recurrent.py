"""Original PyTorch implementations of Mamba-2 SSD and the gated delta recurrence.

The optional training kernels replace only the scan, sharing all parameters and
the same one-frame reference recurrence. See docs/research.md for primary sources.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from poultry.models.layers import CausalConv, RMSNorm


@contextmanager
def ieee_scan_precision():
    """Keep fp32 scan matrix products comparable to the portable recurrence.

    Triton defaults float32 dot products to TF32 independently of Torch's flags.
    Its scoped knob also enters the compilation cache key, so IEEE and TF32
    binaries cannot share a disk-cache entry. Apply consistently to both scans.
    """
    import triton

    with triton.knobs.language.scope():
        triton.knobs.language.fp32_default = "ieee"
        yield


def mamba_scan(x, dt, a, b, c, d, state=None):
    # x [B,T,H,P]; b,c [B,T,N], a,d [H]; S [B,H,P,N].
    s = (
        torch.zeros(
            x.shape[0], x.shape[2], x.shape[3], b.shape[-1], device=x.device, dtype=torch.float32
        )
        if state is None
        else state.float()
    )
    outputs = []
    for t in range(x.shape[1]):
        decay = torch.exp(dt[:, t].float() * a.float())
        update = torch.einsum("bh,bhp,bn->bhpn", dt[:, t].float(), x[:, t].float(), b[:, t].float())
        s = decay[:, :, None, None] * s + update
        outputs.append(
            torch.einsum("bhpn,bn->bhp", s, c[:, t].float()) + d[None, :, None] * x[:, t].float()
        )
    return torch.stack(outputs, dim=1).to(x.dtype), s


def delta_scan(q, k, v, log_decay, beta, state=None):
    # S [B,H,K,V]. Decay first, then correct the decayed key-value prediction.
    s = (
        torch.zeros(
            q.shape[0], q.shape[2], q.shape[3], v.shape[-1], device=q.device, dtype=torch.float32
        )
        if state is None
        else state.float()
    )
    outputs = []
    for t in range(q.shape[1]):
        s = s * log_decay[:, t].float().exp()[:, :, None, None]
        error = v[:, t].float() - torch.einsum("bhk,bhkv->bhv", k[:, t].float(), s)
        s = s + torch.einsum("bhk,bhv,bh->bhkv", k[:, t].float(), error, beta[:, t].float())
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t].float() / math.sqrt(q.shape[-1]), s))
    return torch.stack(outputs, dim=1).to(v.dtype), s


def init_dt(heads):
    dt = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    return nn.Parameter(dt + torch.log(-torch.expm1(-dt)))


class Mamba2Mixer(nn.Module):
    """Single-group Mamba-2: scalar A per head, selective B/C/dt, causal short conv."""

    def __init__(
        self,
        dim,
        state_dim=32,
        head_dim=32,
        expand=2,
        conv_size=4,
        backend="reference",
        chunk_size=64,
    ):
        super().__init__()
        inner = dim * expand
        if inner % head_dim or state_dim < 1:
            raise ValueError("Mamba inner_dim must divide head_dim; state_dim must be positive")
        if backend not in {"reference", "mamba_ssm"}:
            raise ValueError("Mamba backend must be reference or mamba_ssm")
        self.inner, self.heads, self.head_dim, self.state_dim = (
            inner,
            inner // head_dim,
            head_dim,
            state_dim,
        )
        self.backend, self.chunk_size = backend, chunk_size
        self.proj = nn.Linear(dim, 2 * inner + 2 * state_dim + self.heads, bias=False)
        self.conv = CausalConv(inner + 2 * state_dim, conv_size, depthwise=True)
        self.a_log = nn.Parameter(torch.empty(self.heads).uniform_(1, 16).log())
        self.dt_bias = init_dt(self.heads)
        self.d = nn.Parameter(torch.ones(self.heads))
        self.norm = RMSNorm(inner)
        self.out = nn.Linear(inner, dim, bias=False)
        for p in (self.a_log, self.dt_bias, self.d):
            p._no_weight_decay = True

    def forward(self, u, state=None):
        z, xbc, dt = self.proj(u).split(
            [self.inner, self.inner + 2 * self.state_dim, self.heads], -1
        )
        xbc, conv_state = self.conv(xbc, None if state is None else state["conv"])
        x, b, c = F.silu(xbc).split([self.inner, self.state_dim, self.state_dim], -1)
        x = x.reshape(*u.shape[:2], self.heads, self.head_dim)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        a = -self.a_log.float().exp()
        initial = None if state is None else state["ssm"]
        if self.backend == "mamba_ssm" and u.shape[1] > 1:
            if not u.is_cuda:
                raise RuntimeError(
                    "mamba_ssm scan requires CUDA; select reference for CPU/Jetson correctness checks"
                )
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

            with ieee_scan_precision():
                y, final = mamba_chunk_scan_combined(
                    x,
                    dt,
                    a,
                    b[:, :, None],
                    c[:, :, None],
                    self.chunk_size,
                    D=self.d,
                    initial_states=initial,
                    return_final_states=True,
                )
        else:
            y, final = mamba_scan(x, dt, a, b, c, self.d, initial)
        # Mamba2Simple's gate-before-normalization convention.
        y = self.norm(y.flatten(-2) * F.silu(z))
        return self.out(y), {"conv": conv_state, "ssm": final}


class GatedDeltaMixer(nn.Module):
    """Gated delta network with normalized Q/K, short conv and per-head decay/write."""

    def __init__(self, dim, heads=4, head_dim=32, value_expand=2, conv_size=4, backend="reference"):
        super().__init__()
        if heads < 1 or head_dim < 1 or value_expand < 1:
            raise ValueError("Delta dimensions must be positive")
        if backend not in {"reference", "fla"}:
            raise ValueError("Delta backend must be reference or fla")
        self.heads, self.key_dim, self.value_dim = heads, head_dim, head_dim * value_expand
        self.backend = backend
        kd, vd = heads * head_dim, heads * self.value_dim
        self.qkv = nn.Linear(dim, 2 * kd + vd, bias=False)
        self.conv = CausalConv(2 * kd + vd, conv_size, depthwise=True)
        self.gates = nn.Linear(dim, 2 * heads, bias=False)
        self.a_log = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        self.dt_bias = init_dt(heads)
        self.output_gate = nn.Linear(dim, vd, bias=False)
        self.norm = RMSNorm(self.value_dim)
        self.out = nn.Linear(vd, dim, bias=False)
        self.a_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

    def forward(self, u, state=None):
        bsz, length, _ = u.shape
        qkv, conv_state = self.conv(self.qkv(u), None if state is None else state["conv"])
        q, k, v = F.silu(qkv).split(
            [self.heads * self.key_dim, self.heads * self.key_dim, self.heads * self.value_dim], -1
        )
        # CUDA autocast promotes normalize to fp32, while V remains bf16. FLA's
        # matrix products require matching Q/K/V dtypes. Normalize accurately,
        # then restore the projection dtype in BOTH scans so their AMP contract agrees.
        q = F.normalize(q.reshape(bsz, length, self.heads, self.key_dim), dim=-1).to(qkv.dtype)
        k = F.normalize(k.reshape(bsz, length, self.heads, self.key_dim), dim=-1).to(qkv.dtype)
        v = v.reshape(bsz, length, self.heads, self.value_dim)
        decay, beta = self.gates(u).chunk(2, -1)
        log_decay = -self.a_log.float().exp() * F.softplus(decay.float() + self.dt_bias.float())
        beta = beta.sigmoid()
        initial = None if state is None else state["matrix"]
        if self.backend == "fla" and length > 1:
            if not u.is_cuda:
                raise RuntimeError(
                    "FLA scan requires CUDA; select reference for CPU/Jetson correctness checks"
                )
            from fla.ops.gated_delta_rule import (chunk_gated_delta_rule,
                                                 fused_recurrent_gated_delta_rule)

            if q.dtype == torch.float32 and not torch.is_grad_enabled():
                # FLA's native inference recurrence uses fp32 state/reductions. Its
                # chunk WY solver retains lower-precision internal products even
                # with IEEE Triton defaults, and measurably drifts in fp32 eval.
                # Choose the inference kernel explicitly; never switch backends.
                y, final = fused_recurrent_gated_delta_rule(
                    q=q, k=k, v=v, g=log_decay, beta=beta,
                    initial_state=initial, output_final_state=True,
                )
            else:
                with ieee_scan_precision():
                    y, final = chunk_gated_delta_rule(
                        q, k, v, log_decay, beta, initial_state=initial, output_final_state=True
                    )
        else:
            y, final = delta_scan(q, k, v, log_decay, beta, initial)
        gate = self.output_gate(u).reshape(bsz, length, self.heads, self.value_dim)
        y = self.norm(y) * F.silu(gate)
        return self.out(y.flatten(-2)), {"conv": conv_state, "matrix": final}
