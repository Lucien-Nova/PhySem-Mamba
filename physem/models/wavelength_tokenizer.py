"""Wavelength-aware tokenization for hyperspectral patches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


WavelengthMode = Literal["exact", "index_only", "shuffled", "constant", "masked"]
_ALLOWED_MODES = frozenset(
    {"exact", "index_only", "shuffled", "constant", "masked"}
)


@dataclass(frozen=True)
class WavelengthTokenizerOutput:
    """Tokens and the wavelength coordinates actually paired with each band."""

    tokens: torch.Tensor
    effective_wavelengths_nm: torch.Tensor | None


class _ScalarFourierEncoding(nn.Module):
    """Project one normalized scalar through fixed Fourier features."""

    def __init__(self, d_model: int, num_frequencies: int) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be positive")
        if num_frequencies < 1:
            raise ValueError("num_frequencies must be positive")
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=True)
        self.projection = nn.Linear(1 + 2 * num_frequencies, d_model)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * values.unsqueeze(-1) * self.frequencies
        features = torch.cat(
            (values.unsqueeze(-1), torch.sin(angles), torch.cos(angles)), dim=-1
        )
        return self.projection(features)


class WavelengthAwareTokenizer(nn.Module):
    """Implement the execution-plan WAT equation for ``[N, B, P, P]`` patches.

    ``exact`` consumes strictly increasing wavelength metadata. ``shuffled``
    deliberately pairs bands with an explicit permutation of those wavelengths
    for a negative control. ``index_only`` uses normalized band indices, and
    ``masked`` removes wavelength and FWHM encodings. The latter two modes are
    explicit controls and therefore reject wavelength arguments instead of
    silently ignoring them.
    """

    def __init__(
        self,
        patch_size: int,
        d_model: int,
        max_bands: int,
        *,
        use_fwhm: bool = False,
        use_band_position: bool = True,
        metadata_residual_scale: float = 0.0,
        num_frequencies: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd integer")
        if d_model < 1:
            raise ValueError("d_model must be positive")
        if max_bands < 1:
            raise ValueError("max_bands must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.patch_size = patch_size
        self.d_model = d_model
        self.max_bands = max_bands
        self.use_fwhm = use_fwhm
        self.use_band_position = bool(use_band_position)
        if not torch.isfinite(torch.tensor(float(metadata_residual_scale))):
            raise ValueError("metadata_residual_scale must be finite")
        if metadata_residual_scale < 0.0:
            raise ValueError("metadata_residual_scale must be non-negative")
        self.metadata_residual_scale = float(metadata_residual_scale)
        self.spectral_projection = nn.Linear(patch_size * patch_size, d_model)
        self.wavelength_encoding = _ScalarFourierEncoding(d_model, num_frequencies)
        self.fwhm_encoding = _ScalarFourierEncoding(d_model, num_frequencies)
        self.position_embedding = nn.Parameter(torch.empty(max_bands, d_model))
        self.normalization = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        patches: torch.Tensor,
        *,
        mode: WavelengthMode,
        wavelengths_nm: torch.Tensor | None = None,
        fwhm_nm: torch.Tensor | None = None,
        wavelength_permutation: torch.Tensor | None = None,
    ) -> WavelengthTokenizerOutput:
        """Tokenize a hyperspectral patch under one explicit metadata mode."""
        if patches.ndim != 4:
            raise ValueError(
                "patches must have shape [batch, bands, height, width], "
                f"received {tuple(patches.shape)}"
            )
        batch_size, bands, height, width = patches.shape
        if (height, width) != (self.patch_size, self.patch_size):
            raise ValueError(
                f"Expected spatial shape {(self.patch_size, self.patch_size)}, "
                f"received {(height, width)}"
            )
        if bands > self.max_bands:
            raise ValueError(f"Band count {bands} exceeds max_bands={self.max_bands}")
        if mode not in _ALLOWED_MODES:
            raise ValueError(f"Unsupported wavelength mode: {mode}")
        if not torch.is_floating_point(patches):
            raise TypeError("patches must be a floating-point tensor")
        if not torch.isfinite(patches).all():
            raise ValueError("patches contain NaN or Inf")

        spectral = self.spectral_projection(patches.flatten(start_dim=2))
        position = self.position_embedding[:bands].unsqueeze(0)
        if not self.use_band_position:
            position = torch.zeros_like(position)
        metadata = torch.zeros_like(spectral)
        effective_wavelengths: torch.Tensor | None = None

        if mode in {"index_only", "masked"}:
            if wavelengths_nm is not None or fwhm_nm is not None:
                raise ValueError(
                    f"{mode} mode requires wavelengths_nm=None and fwhm_nm=None"
                )
            if wavelength_permutation is not None:
                raise ValueError(f"{mode} mode does not accept a permutation")
            if mode == "index_only":
                denominator = max(bands - 1, 1)
                indices = torch.arange(
                    bands, device=patches.device, dtype=patches.dtype
                ) / float(denominator)
                metadata = self.wavelength_encoding(
                    indices.unsqueeze(0).expand(batch_size, -1)
                )
        else:
            if wavelengths_nm is None:
                raise ValueError(f"{mode} mode requires exact wavelengths_nm")
            effective_wavelengths = _expand_spectral_vector(
                "wavelengths_nm",
                wavelengths_nm,
                batch_size,
                bands,
                device=patches.device,
                dtype=patches.dtype,
            )
            _validate_strictly_increasing(effective_wavelengths, "wavelengths_nm")
            effective_fwhm: torch.Tensor | None = None
            if self.use_fwhm:
                if fwhm_nm is None:
                    raise ValueError("use_fwhm=True requires fwhm_nm")
                effective_fwhm = _expand_spectral_vector(
                    "fwhm_nm",
                    fwhm_nm,
                    batch_size,
                    bands,
                    device=patches.device,
                    dtype=patches.dtype,
                )
                if (effective_fwhm <= 0).any():
                    raise ValueError("fwhm_nm values must be strictly positive")
            elif fwhm_nm is not None:
                raise ValueError("fwhm_nm was provided while use_fwhm=False")

            if mode == "shuffled":
                permutation = _validate_permutation(
                    wavelength_permutation, bands, patches.device
                )
                effective_wavelengths = effective_wavelengths[:, permutation]
                if effective_fwhm is not None:
                    effective_fwhm = effective_fwhm[:, permutation]
            elif mode == "constant":
                if wavelength_permutation is not None:
                    raise ValueError("constant mode does not accept a permutation")
                midpoint = 0.5 * (
                    effective_wavelengths[:, :1]
                    + effective_wavelengths[:, -1:]
                )
                effective_wavelengths = midpoint.expand_as(effective_wavelengths)
                if effective_fwhm is not None:
                    effective_fwhm = effective_fwhm.mean(
                        dim=-1, keepdim=True
                    ).expand_as(effective_fwhm)
            elif wavelength_permutation is not None:
                raise ValueError("wavelength_permutation is only valid in shuffled mode")

            # Fixed unit conversions avoid scene-dependent normalization leakage.
            metadata = self.wavelength_encoding(effective_wavelengths / 1000.0)
            if effective_fwhm is not None:
                metadata = metadata + self.fwhm_encoding(effective_fwhm / 100.0)

        # Keep the historical normalized sum, while allowing an explicit
        # post-normalization metadata residual.  This prevents a high-variance
        # spectral projection from washing out the wavelength-conditioned
        # signal.  A zero scale is an exact no-op for legacy checkpoints.
        tokens = self.normalization(spectral + metadata + position)
        if self.metadata_residual_scale > 0.0:
            tokens = tokens + self.metadata_residual_scale * metadata
        tokens = self.dropout(tokens)
        return WavelengthTokenizerOutput(
            tokens=tokens,
            effective_wavelengths_nm=effective_wavelengths,
        )


def _expand_spectral_vector(
    name: str,
    values: torch.Tensor,
    batch_size: int,
    bands: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if values.ndim == 1:
        if values.shape[0] != bands:
            raise ValueError(f"{name} length must equal the patch band count")
        expanded = values.unsqueeze(0).expand(batch_size, -1)
    elif values.ndim == 2:
        if values.shape != (batch_size, bands):
            raise ValueError(
                f"{name} must have shape [{bands}] or [{batch_size}, {bands}]"
            )
        expanded = values
    else:
        raise ValueError(f"{name} must be one- or two-dimensional")
    expanded = expanded.to(device=device, dtype=dtype)
    if not torch.isfinite(expanded).all():
        raise ValueError(f"{name} contains NaN or Inf")
    if (expanded <= 0).any():
        raise ValueError(f"{name} values must be strictly positive")
    return expanded


def _validate_strictly_increasing(values: torch.Tensor, name: str) -> None:
    if values.shape[-1] > 1 and (values[:, 1:] <= values[:, :-1]).any():
        raise ValueError(f"{name} must be strictly increasing before controls")


def _validate_permutation(
    permutation: torch.Tensor | None, bands: int, device: torch.device
) -> torch.Tensor:
    if permutation is None:
        raise ValueError("shuffled mode requires wavelength_permutation")
    if permutation.ndim != 1 or permutation.shape[0] != bands:
        raise ValueError(f"wavelength_permutation must have shape [{bands}]")
    if permutation.dtype == torch.bool or torch.is_floating_point(permutation):
        raise TypeError("wavelength_permutation must contain integer indices")
    permutation = permutation.to(device=device, dtype=torch.long)
    expected = torch.arange(bands, device=device)
    if not torch.equal(torch.sort(permutation).values, expected):
        raise ValueError("wavelength_permutation must contain every band exactly once")
    return permutation
