"""Attribute-Grounded Semantic Selective Scan gating."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import nn


@dataclass(frozen=True)
class AGSSOutput:
    """Attribute responses, normalized weights, and the bandwise AGSS gate."""

    gate: torch.Tensor
    responses: torch.Tensor
    attribute_weights: torch.Tensor


class AttributeGroundedSelectiveScan(nn.Module):
    """Compute execution-plan AGSS attention and modulate only SSM ``Delta``."""

    def __init__(
        self,
        d_model: int,
        *,
        d_attention: int | None = None,
        gamma: float = 1.0,
        eta: float = 0.2,
        gate_mode: Literal["simplex", "mean_one"] = "simplex",
        gate_max: float = 4.0,
        epsilon: float = 1.0e-8,
    ) -> None:
        super().__init__()
        attention_dim = d_model if d_attention is None else d_attention
        if d_model < 1 or attention_dim < 1:
            raise ValueError("d_model and d_attention must be positive")
        if gamma < 0.0 or eta < 0.0:
            raise ValueError("gamma and eta must be non-negative")
        if gate_mode not in {"simplex", "mean_one"}:
            raise ValueError("gate_mode must be simplex or mean_one")
        if gate_max <= 0.0:
            raise ValueError("gate_max must be positive")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be strictly positive")
        self.query_projection = nn.Linear(d_model, attention_dim, bias=False)
        self.key_projection = nn.Linear(d_model, attention_dim, bias=False)
        self.attention_dim = attention_dim
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.gate_mode = gate_mode
        self.gate_max = float(gate_max)
        self.epsilon = float(epsilon)

    def forward(
        self,
        waveband_tokens: torch.Tensor,
        attribute_tokens: torch.Tensor,
        support: torch.Tensor,
        valid_attributes: torch.Tensor,
        *,
        attribute_weights: torch.Tensor | None = None,
    ) -> AGSSOutput:
        """Return the band gate while preserving invalid-attribute degradation."""
        if waveband_tokens.ndim != 3:
            raise ValueError("waveband_tokens must have shape [batch, bands, d_model]")
        batch_size, bands, d_model = waveband_tokens.shape
        if d_model != self.query_projection.in_features:
            raise ValueError("waveband token dimension does not match d_model")
        attributes = _expand_attribute_tokens(
            attribute_tokens, batch_size, d_model, waveband_tokens
        )
        num_attributes = attributes.shape[1]
        support = _expand_support(
            support, batch_size, num_attributes, bands, waveband_tokens
        )
        valid = _expand_valid_mask(
            valid_attributes,
            batch_size,
            num_attributes,
            waveband_tokens.device,
        )
        if not torch.isfinite(support).all() or (support < 0).any() or (support > 1).any():
            raise ValueError("support values must be finite and lie in [0, 1]")

        queries = self.query_projection(attributes)
        keys = self.key_projection(waveband_tokens)
        scores = torch.einsum("nkd,nbd->nkb", queries, keys)
        scores = scores / math.sqrt(float(self.attention_dim))
        scores = scores + self.gamma * torch.log(support + self.epsilon)
        responses = torch.softmax(scores, dim=-1)
        responses = responses * valid.unsqueeze(-1).to(responses.dtype)

        normalized_weights = _normalize_attribute_weights(
            attribute_weights,
            valid,
            dtype=waveband_tokens.dtype,
            device=waveband_tokens.device,
        )
        gate = torch.einsum("nk,nkb->nb", normalized_weights, responses)
        if self.gate_mode == "mean_one":
            gate_mean = gate.mean(dim=-1, keepdim=True)
            gate = (gate / gate_mean.clamp_min(self.epsilon)).clamp(
                min=0.0, max=self.gate_max
            )
        return AGSSOutput(
            gate=gate,
            responses=responses,
            attribute_weights=normalized_weights,
        )

    def modulate_delta(self, delta: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply ``Delta' = Delta * (1 + eta * g)`` without touching B or C."""
        if delta.ndim != 3:
            raise ValueError("delta must have shape [batch, bands, channels]")
        if gate.shape != delta.shape[:2]:
            raise ValueError("gate must match delta's batch and band dimensions")
        if not torch.isfinite(delta).all() or not torch.isfinite(gate).all():
            raise ValueError("delta and gate must be finite")
        return delta * (1.0 + self.eta * gate.unsqueeze(-1))


def _expand_attribute_tokens(
    tokens: torch.Tensor,
    batch_size: int,
    d_model: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    if tokens.ndim == 2:
        if tokens.shape[-1] != d_model:
            raise ValueError("attribute token dimension does not match d_model")
        tokens = tokens.unsqueeze(0).expand(batch_size, -1, -1)
    elif tokens.ndim != 3 or tokens.shape[0] != batch_size or tokens.shape[-1] != d_model:
        raise ValueError(
            "attribute_tokens must have shape [attributes, d_model] or "
            "[batch, attributes, d_model]"
        )
    tokens = tokens.to(device=reference.device, dtype=reference.dtype)
    if not torch.isfinite(tokens).all():
        raise ValueError("attribute_tokens contains NaN or Inf")
    return tokens


def _expand_support(
    support: torch.Tensor,
    batch_size: int,
    attributes: int,
    bands: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    if support.ndim == 2 and support.shape == (attributes, bands):
        support = support.unsqueeze(0).expand(batch_size, -1, -1)
    elif support.ndim != 3 or support.shape != (batch_size, attributes, bands):
        raise ValueError(
            "support must have shape [attributes, bands] or "
            "[batch, attributes, bands]"
        )
    return support.to(device=reference.device, dtype=reference.dtype)


def _expand_valid_mask(
    valid: torch.Tensor,
    batch_size: int,
    attributes: int,
    device: torch.device,
) -> torch.Tensor:
    if valid.dtype != torch.bool:
        raise TypeError("valid_attributes must be boolean")
    if valid.ndim == 1 and valid.shape[0] == attributes:
        valid = valid.unsqueeze(0).expand(batch_size, -1)
    elif valid.ndim != 2 or valid.shape != (batch_size, attributes):
        raise ValueError(
            "valid_attributes must have shape [attributes] or [batch, attributes]"
        )
    return valid.to(device=device)


def _normalize_attribute_weights(
    weights: torch.Tensor | None,
    valid: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if weights is None:
        masked = valid.to(dtype=dtype)
    else:
        if weights.ndim == 1 and weights.shape[0] == valid.shape[1]:
            weights = weights.unsqueeze(0).expand(valid.shape[0], -1)
        elif weights.ndim != 2 or weights.shape != valid.shape:
            raise ValueError(
                "attribute_weights must have shape [attributes] or "
                "[batch, attributes]"
            )
        weights = weights.to(device=device, dtype=dtype)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("attribute_weights must be finite and non-negative")
        masked = weights * valid.to(dtype=dtype)
    totals = masked.sum(dim=-1, keepdim=True)
    has_valid = valid.any(dim=-1, keepdim=True)
    if ((totals <= 0) & has_valid).any():
        raise ValueError("Valid attributes must receive positive total weight")
    return torch.where(has_valid, masked / totals.clamp_min(1.0e-12), masked)
