"""Auditable wavelength and removed-band index operations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar


T = TypeVar("T")


def retained_band_indices(
    original_band_count: int,
    removed_band_indices_original: Sequence[int],
) -> tuple[int, ...]:
    """Return original indices retained after an explicit band removal.

    Indices always refer to the original, unfiltered spectral axis. Duplicate,
    negative, out-of-range, or non-integer indices are rejected rather than
    silently normalized.
    """
    if isinstance(original_band_count, bool) or original_band_count < 1:
        raise ValueError("original_band_count must be a positive integer")
    if not isinstance(original_band_count, int):
        raise TypeError("original_band_count must be an integer")

    removed = tuple(removed_band_indices_original)
    if any(isinstance(index, bool) or not isinstance(index, int) for index in removed):
        raise TypeError("Removed band indices must be integers")
    if len(set(removed)) != len(removed):
        raise ValueError("Removed band indices must be unique")
    if tuple(sorted(removed)) != removed:
        raise ValueError("Removed band indices must be sorted in ascending order")
    if any(index < 0 or index >= original_band_count for index in removed):
        raise ValueError("Removed band index is outside the original spectral axis")

    removed_set = set(removed)
    return tuple(
        index for index in range(original_band_count) if index not in removed_set
    )


def remove_bands(
    values: Sequence[T],
    removed_band_indices_original: Sequence[int],
) -> tuple[T, ...]:
    """Remove entries using indices defined on the original spectral axis."""
    retained = retained_band_indices(len(values), removed_band_indices_original)
    return tuple(values[index] for index in retained)
