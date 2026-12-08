"""Tests for the bounded AGSS token-contrast pathway."""

from __future__ import annotations

import torch

from physem.models import WavelengthSemanticSpectralBranch


def _branch(scale: float) -> WavelengthSemanticSpectralBranch:
    return WavelengthSemanticSpectralBranch(
        patch_size=3,
        d_model=8,
        max_bands=8,
        scan_backend="reference",
        agss_eta=0.0,
        agss_feature_scale=scale,
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    patches = torch.randn(2, 6, 3, 3)
    wavelengths = torch.tensor([430.0, 500.0, 610.0, 700.0, 810.0, 920.0])
    attributes = torch.randn(2, 8)
    ranges = torch.tensor([[430.0, 540.0], [680.0, 760.0]])
    return patches, wavelengths, attributes, ranges


def test_agss_token_contrast_is_exact_identity_when_scale_is_zero() -> None:
    torch.manual_seed(1001)
    patches, wavelengths, attributes, ranges = _inputs()
    branch = _branch(0.0).eval()
    with torch.no_grad():
        baseline = branch(
            patches,
            wavelength_mode="exact",
            wavelengths_nm=wavelengths,
            attribute_tokens=attributes,
            attribute_ranges_nm=ranges,
        )
        disabled = branch(
            patches,
            wavelength_mode="exact",
            wavelengths_nm=wavelengths,
            attribute_tokens=attributes,
            attribute_ranges_nm=ranges,
            apply_agss=False,
        )
    assert torch.equal(baseline.agss_token_contrast, torch.zeros_like(baseline.agss_token_contrast))
    # The scale-zero configuration is retained as the exact backward-compatible
    # path; AGSS may still expose its gate and Delta diagnostics.
    assert torch.equal(baseline.tokens, disabled.tokens)


def test_agss_token_contrast_changes_features_and_is_bounded() -> None:
    torch.manual_seed(1002)
    patches, wavelengths, attributes, ranges = _inputs()
    branch = _branch(0.5).eval()
    assert branch.agss_feature_projection is not None
    with torch.no_grad():
        branch.agss_feature_projection.weight.copy_(0.1 * torch.eye(8))
    with torch.no_grad():
        output = branch(
            patches,
            wavelength_mode="exact",
            wavelengths_nm=wavelengths,
            attribute_tokens=attributes,
            attribute_ranges_nm=ranges,
        )
        disabled = branch(
            patches,
            wavelength_mode="exact",
            wavelengths_nm=wavelengths,
            attribute_tokens=attributes,
            attribute_ranges_nm=ranges,
            apply_agss=False,
        )
    assert output.agss_token_contrast.abs().max() <= 1.0
    assert output.agss_token_contrast.abs().sum() > 0
    assert not torch.equal(output.features, disabled.features)


def test_agss_feature_scale_is_validated() -> None:
    for invalid in (-0.1, 1.1):
        try:
            _branch(invalid)
        except ValueError as error:
            assert "agss_feature_scale" in str(error)
        else:
            raise AssertionError("Invalid AGSS feature scale was accepted")
