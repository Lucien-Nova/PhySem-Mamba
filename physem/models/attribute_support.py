"""Differentiable attribute-to-wavelength support masks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class AttributeSupportOutput:
    """Soft support values and the sensor-valid attribute mask."""

    support: torch.Tensor
    valid_attributes: torch.Tensor


class AttributeWavelengthSupport(nn.Module):
    """Build the support matrix defined in execution-plan Section 6.3."""

    def __init__(self, smoothing_nm: float = 10.0) -> None:
        super().__init__()
        if smoothing_nm <= 0.0:
            raise ValueError("smoothing_nm must be strictly positive")
        self.smoothing_nm = float(smoothing_nm)

    def forward(
        self,
        wavelengths_nm: torch.Tensor,
        attribute_ranges_nm: torch.Tensor,
        *,
        attribute_mask: torch.Tensor | None = None,
    ) -> AttributeSupportOutput:
        """Return ``M[k,b]`` and mask attributes outside sensor coverage."""
        wavelengths = _as_batched_wavelengths(wavelengths_nm)
        ranges = _as_batched_ranges(
            attribute_ranges_nm,
            batch_size=wavelengths.shape[0],
            device=wavelengths.device,
            dtype=wavelengths.dtype,
        )
        if not torch.isfinite(wavelengths).all() or (wavelengths <= 0).any():
            raise ValueError("wavelengths_nm must be finite and strictly positive")
        if not torch.isfinite(ranges).all():
            raise ValueError("attribute_ranges_nm contains NaN or Inf")
        low, high = ranges.unbind(dim=-1)
        if (low >= high).any():
            raise ValueError("Every attribute range must satisfy minimum < maximum")

        sensor_min = wavelengths.min(dim=-1).values.unsqueeze(-1)
        sensor_max = wavelengths.max(dim=-1).values.unsqueeze(-1)
        valid = (high >= sensor_min) & (low <= sensor_max)
        if attribute_mask is not None:
            mask = _as_batched_attribute_mask(
                attribute_mask,
                batch_size=wavelengths.shape[0],
                attributes=ranges.shape[1],
                device=wavelengths.device,
            )
            valid = valid & mask

        wave = wavelengths.unsqueeze(1)
        support = torch.sigmoid((wave - low.unsqueeze(-1)) / self.smoothing_nm)
        support = support * torch.sigmoid(
            (high.unsqueeze(-1) - wave) / self.smoothing_nm
        )
        support = support * valid.unsqueeze(-1).to(dtype=support.dtype)
        return AttributeSupportOutput(
            support=support,
            valid_attributes=valid,
        )


def _as_batched_wavelengths(wavelengths: torch.Tensor) -> torch.Tensor:
    if wavelengths.ndim == 1:
        wavelengths = wavelengths.unsqueeze(0)
    elif wavelengths.ndim != 2:
        raise ValueError("wavelengths_nm must have shape [bands] or [batch, bands]")
    if not torch.is_floating_point(wavelengths):
        wavelengths = wavelengths.float()
    return wavelengths


def _as_batched_ranges(
    ranges: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if ranges.ndim == 2:
        if ranges.shape[-1] != 2:
            raise ValueError("attribute_ranges_nm must end with [minimum, maximum]")
        ranges = ranges.unsqueeze(0).expand(batch_size, -1, -1)
    elif ranges.ndim == 3:
        if ranges.shape[0] != batch_size or ranges.shape[-1] != 2:
            raise ValueError(
                "Batched attribute_ranges_nm must have shape [batch, attributes, 2]"
            )
    else:
        raise ValueError(
            "attribute_ranges_nm must have shape [attributes, 2] or "
            "[batch, attributes, 2]"
        )
    return ranges.to(device=device, dtype=dtype)


def _as_batched_attribute_mask(
    mask: torch.Tensor,
    *,
    batch_size: int,
    attributes: int,
    device: torch.device,
) -> torch.Tensor:
    if mask.dtype != torch.bool:
        raise TypeError("attribute_mask must be boolean")
    if mask.ndim == 1 and mask.shape[0] == attributes:
        mask = mask.unsqueeze(0).expand(batch_size, -1)
    elif mask.ndim != 2 or mask.shape != (batch_size, attributes):
        raise ValueError(
            "attribute_mask must have shape [attributes] or [batch, attributes]"
        )
    return mask.to(device=device)
