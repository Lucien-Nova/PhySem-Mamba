"""Sensor-coverage masks for source-audited spectral attributes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from physem.knowledge.schema import ClassKnowledge


@dataclass(frozen=True)
class SensorValidityMask:
    """Padded class/attribute mask and its explicit sensor policy."""

    class_ids: tuple[int, ...]
    attribute_counts: tuple[int, ...]
    valid_attributes: torch.Tensor
    physical_experiments_enabled: bool
    wavelength_trust_level: str | None
    coverage_nm: tuple[float, float] | None

    def for_class(self, class_id: int) -> torch.Tensor:
        """Return the unpadded attribute mask for one class ID."""
        try:
            class_index = self.class_ids.index(class_id)
        except ValueError as error:
            raise KeyError(f"Unknown class_id: {class_id}") from error
        count = self.attribute_counts[class_index]
        return self.valid_attributes[class_index, :count]


def build_sensor_validity_mask(
    classes: Sequence[ClassKnowledge],
    wavelengths_nm: Sequence[float] | torch.Tensor | None,
    *,
    physical_experiments_enabled: bool,
    wavelength_trust_level: str | None,
) -> SensorValidityMask:
    """Mask attributes outside trusted coverage or disable all physical use.

    When physical experiments are disabled, the function intentionally returns
    an all-false mask even if an untrusted wavelength vector was supplied.
    When they are enabled, exact wavelengths and trust level A/B are mandatory.
    """
    if not classes:
        raise ValueError("classes must contain at least one knowledge record")
    for record in classes:
        record.validate()
    class_ids = tuple(record.class_id for record in classes)
    if len(set(class_ids)) != len(class_ids):
        raise ValueError("class IDs must be unique")
    counts = tuple(len(record.spectral_attributes) for record in classes)
    max_attributes = max(counts, default=0)
    mask = torch.zeros((len(classes), max_attributes), dtype=torch.bool)

    if not physical_experiments_enabled:
        return SensorValidityMask(
            class_ids=class_ids,
            attribute_counts=counts,
            valid_attributes=mask,
            physical_experiments_enabled=False,
            wavelength_trust_level=wavelength_trust_level,
            coverage_nm=None,
        )
    if wavelength_trust_level not in {"A", "B"}:
        raise ValueError("Physical experiments require wavelength trust level A or B")
    wavelengths = _validate_wavelengths(wavelengths_nm)
    sensor_min = float(wavelengths[0])
    sensor_max = float(wavelengths[-1])
    for class_index, record in enumerate(classes):
        for attribute_index, attribute in enumerate(record.spectral_attributes):
            low, high = attribute.range_nm
            mask[class_index, attribute_index] = (
                float(high) >= sensor_min and float(low) <= sensor_max
            )
    return SensorValidityMask(
        class_ids=class_ids,
        attribute_counts=counts,
        valid_attributes=mask,
        physical_experiments_enabled=True,
        wavelength_trust_level=wavelength_trust_level,
        coverage_nm=(sensor_min, sensor_max),
    )


def _validate_wavelengths(
    wavelengths_nm: Sequence[float] | torch.Tensor | None,
) -> tuple[float, ...]:
    if wavelengths_nm is None:
        raise ValueError("Physical experiments require exact wavelengths_nm")
    if isinstance(wavelengths_nm, torch.Tensor):
        if wavelengths_nm.ndim != 1:
            raise ValueError("wavelengths_nm must be one-dimensional")
        values = tuple(float(value) for value in wavelengths_nm.detach().cpu().tolist())
    else:
        values = tuple(wavelengths_nm)
    if not values:
        raise ValueError("wavelengths_nm must not be empty")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError("wavelengths_nm must be finite and strictly positive")
    if any(float(right) <= float(left) for left, right in zip(values, values[1:])):
        raise ValueError("wavelengths_nm must be strictly increasing")
    return tuple(float(value) for value in values)
