"""AGSS degradation and delta-only modulation tests."""

from __future__ import annotations

import torch

from physem.models import AttributeGroundedSelectiveScan


def test_eta_zero_is_exact_identity_for_delta() -> None:
    module = AttributeGroundedSelectiveScan(d_model=8, eta=0.0)
    delta = torch.rand(2, 6, 8) + 0.1
    gate = torch.rand(2, 6)
    assert torch.equal(module.modulate_delta(delta, gate), delta)


def test_no_valid_attributes_produces_zero_gate_and_exact_degradation() -> None:
    module = AttributeGroundedSelectiveScan(d_model=8, eta=0.2)
    waveband_tokens = torch.randn(2, 6, 8)
    attribute_tokens = torch.randn(3, 8)
    support = torch.zeros(2, 3, 6)
    valid = torch.zeros(2, 3, dtype=torch.bool)
    output = module(waveband_tokens, attribute_tokens, support, valid)
    assert torch.equal(output.gate, torch.zeros(2, 6))
    assert torch.equal(output.responses, torch.zeros(2, 3, 6))
    delta = torch.rand(2, 6, 8) + 0.1
    assert torch.equal(module.modulate_delta(delta, output.gate), delta)


def test_valid_attribute_response_normalizes_over_bands() -> None:
    module = AttributeGroundedSelectiveScan(d_model=8)
    output = module(
        torch.randn(1, 5, 8),
        torch.randn(2, 8),
        torch.full((2, 5), 0.5),
        torch.tensor([True, False]),
    )
    assert torch.allclose(output.responses[0, 0].sum(), torch.tensor(1.0))
    assert torch.equal(output.responses[0, 1], torch.zeros(5))
    assert torch.allclose(output.gate.sum(), torch.tensor(1.0))
