"""Pure-PyTorch selective state-space reference used only for smoke tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ReferenceSSMOutput:
    """Reference block activations and its raw/modulated step sizes."""

    tokens: torch.Tensor
    delta: torch.Tensor
    modulated_delta: torch.Tensor


class ReferenceSelectiveStateSpaceBlock(nn.Module):
    """A stable diagonal selective recurrence for interface and gradient tests.

    This module is intentionally not presented as the final CenterMamba
    backbone. It exposes the exact ``Delta`` hook required by AGSS while the
    project's final scan order and optimized Mamba kernel are still unresolved.
    """

    def __init__(self, d_model: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.normalization = nn.LayerNorm(d_model)
        self.input_projection = nn.Linear(d_model, d_model)
        self.delta_projection = nn.Linear(d_model, d_model)
        self.b_projection = nn.Linear(d_model, d_model)
        self.c_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        self.log_decay_rate = nn.Parameter(torch.zeros(d_model))
        self.skip = nn.Parameter(torch.ones(d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        agss_gate: torch.Tensor | None = None,
        agss_eta: float = 0.0,
    ) -> ReferenceSSMOutput:
        """Scan the spectral sequence and optionally modulate only ``Delta``."""
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape [batch, bands, d_model]")
        if agss_eta < 0.0:
            raise ValueError("agss_eta must be non-negative")
        normalized = self.normalization(tokens)
        inputs = torch.tanh(self.input_projection(normalized))
        delta = F.softplus(self.delta_projection(normalized)) + 1.0e-4
        if agss_gate is None:
            modulated_delta = delta
        else:
            if agss_gate.shape != tokens.shape[:2]:
                raise ValueError("agss_gate must have shape [batch, bands]")
            if not torch.isfinite(agss_gate).all():
                raise ValueError("agss_gate contains NaN or Inf")
            modulated_delta = delta * (1.0 + agss_eta * agss_gate.unsqueeze(-1))

        b_values = torch.sigmoid(self.b_projection(normalized))
        c_values = torch.sigmoid(self.c_projection(normalized))
        decay_rate = F.softplus(self.log_decay_rate).view(1, -1)
        state = torch.zeros_like(inputs[:, 0])
        outputs: list[torch.Tensor] = []
        for band_index in range(tokens.shape[1]):
            transition = torch.exp(
                -decay_rate * modulated_delta[:, band_index]
            )
            drive = b_values[:, band_index] * inputs[:, band_index]
            state = transition * state + (1.0 - transition) * drive
            outputs.append(
                c_values[:, band_index] * state
                + self.skip * inputs[:, band_index]
            )
        scanned = torch.stack(outputs, dim=1)
        result = tokens + self.dropout(self.output_projection(scanned))
        return ReferenceSSMOutput(
            tokens=result,
            delta=delta,
            modulated_delta=modulated_delta,
        )
