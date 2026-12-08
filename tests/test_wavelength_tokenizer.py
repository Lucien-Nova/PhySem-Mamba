"""Shape, control-mode, metadata, and gradient tests for WAT."""

from __future__ import annotations

import pytest
import torch

from physem.models import WavelengthAwareTokenizer


WAVELENGTHS_NM = torch.tensor([401.81, 448.37, 517.26, 663.92, 905.44])
FWHM_NM = torch.tensor([4.9, 5.1, 5.4, 5.8, 6.2])


def test_exact_wavelength_tokenizer_shape_and_gradient() -> None:
    tokenizer = WavelengthAwareTokenizer(
        patch_size=3,
        d_model=12,
        max_bands=8,
        use_fwhm=True,
    )
    patches = torch.randn(2, 5, 3, 3, requires_grad=True)
    output = tokenizer(
        patches,
        mode="exact",
        wavelengths_nm=WAVELENGTHS_NM,
        fwhm_nm=FWHM_NM,
    )
    assert output.tokens.shape == (2, 5, 12)
    assert output.effective_wavelengths_nm is not None
    assert output.effective_wavelengths_nm.shape == (2, 5)
    weights = torch.arange(1, 13, dtype=output.tokens.dtype)
    (output.tokens * weights).mean().backward()
    assert patches.grad is not None
    assert torch.isfinite(patches.grad).all()
    assert patches.grad.abs().sum() > 0


def test_explicit_control_modes_do_not_silently_use_metadata() -> None:
    tokenizer = WavelengthAwareTokenizer(3, 8, 8)
    patches = torch.randn(1, 5, 3, 3)
    index_output = tokenizer(patches, mode="index_only")
    masked_output = tokenizer(patches, mode="masked")
    assert index_output.effective_wavelengths_nm is None
    assert masked_output.effective_wavelengths_nm is None
    assert not torch.equal(index_output.tokens, masked_output.tokens)
    with pytest.raises(ValueError, match="requires wavelengths_nm=None"):
        tokenizer(
            patches,
            mode="index_only",
            wavelengths_nm=WAVELENGTHS_NM,
        )


def test_shuffled_mode_requires_an_explicit_valid_permutation() -> None:
    tokenizer = WavelengthAwareTokenizer(3, 8, 8)
    patches = torch.randn(1, 5, 3, 3)
    exact = tokenizer(
        patches,
        mode="exact",
        wavelengths_nm=WAVELENGTHS_NM,
    )
    permutation = torch.tensor([4, 1, 3, 0, 2])
    shuffled = tokenizer(
        patches,
        mode="shuffled",
        wavelengths_nm=WAVELENGTHS_NM,
        wavelength_permutation=permutation,
    )
    assert shuffled.effective_wavelengths_nm is not None
    assert torch.equal(
        shuffled.effective_wavelengths_nm[0], WAVELENGTHS_NM[permutation]
    )
    assert not torch.equal(exact.tokens, shuffled.tokens)
    with pytest.raises(ValueError, match="requires wavelength_permutation"):
        tokenizer(patches, mode="shuffled", wavelengths_nm=WAVELENGTHS_NM)
    with pytest.raises(ValueError, match="every band exactly once"):
        tokenizer(
            patches,
            mode="shuffled",
            wavelengths_nm=WAVELENGTHS_NM,
            wavelength_permutation=torch.tensor([0, 0, 1, 2, 3]),
        )


def test_exact_mode_rejects_missing_or_nonmonotonic_wavelengths() -> None:
    tokenizer = WavelengthAwareTokenizer(3, 8, 8)
    patches = torch.randn(1, 5, 3, 3)
    with pytest.raises(ValueError, match="requires exact wavelengths"):
        tokenizer(patches, mode="exact")
    with pytest.raises(ValueError, match="strictly increasing"):
        tokenizer(
            patches,
            mode="exact",
            wavelengths_nm=torch.tensor([401.0, 500.0, 500.0, 700.0, 900.0]),
        )


def test_fwhm_contract_is_strict() -> None:
    patches = torch.randn(1, 5, 3, 3)
    with pytest.raises(ValueError, match="requires fwhm_nm"):
        WavelengthAwareTokenizer(3, 8, 8, use_fwhm=True)(
            patches,
            mode="exact",
            wavelengths_nm=WAVELENGTHS_NM,
        )


def test_constant_mode_replaces_wavelengths_with_sensor_midpoint() -> None:
    tokenizer = WavelengthAwareTokenizer(3, 8, 8, use_band_position=False)
    patches = torch.randn(1, 5, 3, 3)
    output = tokenizer(
        patches,
        mode="constant",
        wavelengths_nm=WAVELENGTHS_NM,
    )
    assert output.effective_wavelengths_nm is not None
    expected = torch.full_like(
        WAVELENGTHS_NM,
        0.5 * (WAVELENGTHS_NM[0] + WAVELENGTHS_NM[-1]),
    )
    torch.testing.assert_close(output.effective_wavelengths_nm[0], expected)


def test_band_position_can_be_disabled_without_removing_its_parameter() -> None:
    with_position = WavelengthAwareTokenizer(3, 8, 8, use_band_position=True)
    without_position = WavelengthAwareTokenizer(3, 8, 8, use_band_position=False)
    without_position.load_state_dict(with_position.state_dict())
    patches = torch.randn(1, 5, 3, 3)
    exact_with = with_position(
        patches, mode="exact", wavelengths_nm=WAVELENGTHS_NM
    )
    exact_without = without_position(
        patches, mode="exact", wavelengths_nm=WAVELENGTHS_NM
    )
    assert with_position.position_embedding.numel() == (
        without_position.position_embedding.numel()
    )
    assert not torch.equal(exact_with.tokens, exact_without.tokens)
    with pytest.raises(ValueError, match="use_fwhm=False"):
        WavelengthAwareTokenizer(3, 8, 8, use_fwhm=False)(
            patches,
            mode="exact",
            wavelengths_nm=WAVELENGTHS_NM,
            fwhm_nm=FWHM_NM,
        )
