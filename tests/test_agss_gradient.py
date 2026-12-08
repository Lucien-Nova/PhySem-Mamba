"""Gradient-flow tests for AGSS attention and delta modulation."""

from __future__ import annotations

import torch

from physem.models import AttributeGroundedSelectiveScan


def test_agss_gradients_reach_waveband_and_attribute_tokens() -> None:
    module = AttributeGroundedSelectiveScan(d_model=8, eta=0.3)
    waveband_tokens = torch.randn(2, 6, 8, requires_grad=True)
    attribute_tokens = torch.randn(2, 3, 8, requires_grad=True)
    support = torch.sigmoid(torch.randn(2, 3, 6))
    valid = torch.ones(2, 3, dtype=torch.bool)
    output = module(waveband_tokens, attribute_tokens, support, valid)
    delta = torch.ones(2, 6, 8)
    modulated = module.modulate_delta(delta, output.gate)
    band_weights = torch.arange(1, 7, dtype=modulated.dtype).view(1, 6, 1)
    loss = (modulated * band_weights).sum()
    loss.backward()
    for gradient in (waveband_tokens.grad, attribute_tokens.grad):
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
    assert module.query_projection.weight.grad is not None
    assert module.key_projection.weight.grad is not None
