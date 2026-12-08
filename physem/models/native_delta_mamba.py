"""Native Mamba-1 selective scan with an explicit post-softplus Delta hook."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import (
        selective_scan_fn as _selective_scan_fn,
    )
except (ImportError, OSError) as _native_import_error:
    _selective_scan_fn = None
    _NATIVE_IMPORT_ERROR: BaseException | None = _native_import_error
else:
    _NATIVE_IMPORT_ERROR = None


@dataclass(frozen=True)
class NativeDeltaHookMambaOutput:
    """Block output and scan parameters exposed for delta-only audits."""

    tokens: torch.Tensor
    delta: torch.Tensor
    modulated_delta: torch.Tensor
    b_values: torch.Tensor
    c_values: torch.Tensor


def native_selective_scan_available() -> bool:
    """Return whether the native extension is importable and CUDA is visible."""
    return _selective_scan_fn is not None and torch.cuda.is_available()


class NativeDeltaHookMambaBlock(nn.Module):
    """Mamba-1 block that lets AGSS modulate only the effective scan Delta.

    This is an explicitly named engineering block, not a claim to reproduce
    the unresolved CenterMamba scan order. The input-dependent ``B`` and ``C``
    projections are computed once and passed to the native selective scan
    unchanged. ``Delta`` is made positive with ``softplus`` before applying
    ``Delta' = Delta * (1 + eta * gate)``; the native kernel therefore runs
    with ``delta_softplus=False`` and no delta bias.

    There is deliberately no CPU or Python selective-scan fallback.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1.0e-4,
        conv_bias: bool = True,
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model < 1 or d_state < 1 or d_conv < 1 or expand < 1:
            raise ValueError("Mamba dimensions must be positive")
        if dt_rank is not None and dt_rank < 1:
            raise ValueError("dt_rank must be positive when provided")
        if not 0.0 < dt_min < dt_max:
            raise ValueError("dt bounds must satisfy 0 < dt_min < dt_max")
        if dt_init_floor <= 0.0:
            raise ValueError("dt_init_floor must be strictly positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.expand * self.d_model
        self.dt_rank = (
            math.ceil(self.d_model / 16) if dt_rank is None else int(dt_rank)
        )

        self.normalization = nn.LayerNorm(self.d_model)
        self.in_projection = nn.Linear(
            self.d_model, 2 * self.d_inner, bias=bias
        )
        self.convolution = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            bias=conv_bias,
        )
        self.x_projection = nn.Linear(
            self.d_inner,
            self.dt_rank + 2 * self.d_state,
            bias=False,
        )
        self.delta_projection = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.output_projection = nn.Linear(self.d_inner, self.d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

        delta_scale = self.dt_rank**-0.5
        nn.init.uniform_(
            self.delta_projection.weight, -delta_scale, delta_scale
        )
        initial_delta = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inverse_softplus = initial_delta + torch.log(-torch.expm1(-initial_delta))
        with torch.no_grad():
            self.delta_projection.bias.copy_(inverse_softplus)
        self.delta_projection.bias._no_reinit = True  # type: ignore[attr-defined]

        state_indices = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        state_matrix = state_indices.unsqueeze(0).expand(self.d_inner, -1)
        self.a_log = nn.Parameter(torch.log(state_matrix).contiguous())
        self.a_log._no_weight_decay = True  # type: ignore[attr-defined]
        self.skip = nn.Parameter(torch.ones(self.d_inner))
        self.skip._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        agss_gate: torch.Tensor | None = None,
        agss_eta: float = 0.0,
    ) -> NativeDeltaHookMambaOutput:
        """Run the native CUDA scan after an optional delta-only modulation."""
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape [batch, bands, d_model]")
        if tokens.shape[-1] != self.d_model:
            raise ValueError("token dimension does not match d_model")
        if tokens.shape[1] < 1:
            raise ValueError("tokens must contain at least one band")
        if not torch.is_floating_point(tokens):
            raise TypeError("tokens must be floating point")
        if not tokens.is_cuda:
            raise RuntimeError(
                "NativeDeltaHookMambaBlock requires CUDA; no reference fallback exists"
            )
        if not math.isfinite(agss_eta) or agss_eta < 0.0:
            raise ValueError("agss_eta must be finite and non-negative")
        scan_fn = _require_native_scan()

        batch_size, sequence_length, _ = tokens.shape
        normalized = self.normalization(tokens)
        xz = self.in_projection(normalized).transpose(1, 2).contiguous()
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.convolution(x)[..., :sequence_length])

        projected = self.x_projection(x.transpose(1, 2))
        delta_low_rank, b_values, c_values = torch.split(
            projected,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        raw_delta = self.delta_projection(delta_low_rank)
        delta = F.softplus(raw_delta).transpose(1, 2).contiguous()
        gate = _validate_gate(
            agss_gate,
            batch_size=batch_size,
            sequence_length=sequence_length,
            reference=tokens,
        )
        if gate is None or agss_eta == 0.0:
            modulated_delta = delta
        else:
            modulation = 1.0 + agss_eta * gate.unsqueeze(1).to(delta.dtype)
            modulated_delta = delta * modulation

        scan_b = b_values.transpose(1, 2).contiguous()
        scan_c = c_values.transpose(1, 2).contiguous()
        transition = -torch.exp(self.a_log.float())
        scanned = scan_fn(
            x,
            modulated_delta,
            transition,
            scan_b,
            scan_c,
            self.skip.float(),
            z=z,
            delta_bias=None,
            delta_softplus=False,
        )
        scanned_tokens = scanned.transpose(1, 2)
        output_tokens = tokens + self.dropout(
            self.output_projection(scanned_tokens)
        )
        return NativeDeltaHookMambaOutput(
            tokens=output_tokens,
            delta=delta.transpose(1, 2),
            modulated_delta=modulated_delta.transpose(1, 2),
            b_values=b_values,
            c_values=c_values,
        )


def _require_native_scan() -> Callable[..., torch.Tensor]:
    if _selective_scan_fn is None:
        message = "mamba-ssm native selective_scan_cuda is unavailable"
        if _NATIVE_IMPORT_ERROR is None:
            raise RuntimeError(message)
        raise RuntimeError(message) from _NATIVE_IMPORT_ERROR
    return _selective_scan_fn  # type: ignore[return-value]


def _validate_gate(
    gate: torch.Tensor | None,
    *,
    batch_size: int,
    sequence_length: int,
    reference: torch.Tensor,
) -> torch.Tensor | None:
    if gate is None:
        return None
    if gate.shape != (batch_size, sequence_length):
        raise ValueError("agss_gate must have shape [batch, bands]")
    if not torch.is_floating_point(gate):
        raise TypeError("agss_gate must be floating point")
    if gate.device != reference.device:
        raise ValueError("agss_gate must be on the same device as tokens")
    if not torch.isfinite(gate).all():
        raise ValueError("agss_gate contains NaN or Inf")
    if (gate < 0).any() or (gate > 1).any():
        raise ValueError("agss_gate values must lie in [0, 1]")
    return gate
