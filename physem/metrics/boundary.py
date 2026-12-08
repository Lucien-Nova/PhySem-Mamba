"""Unified boundary/interior reports over an explicit evaluation mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from physem.metrics.classification import ClassificationReport, classification_report


@dataclass(frozen=True)
class BoundaryClassificationReport:
    """Separate classification reports and their signed Macro-F1 gap."""

    boundary: ClassificationReport
    interior: ClassificationReport
    boundary_minus_interior_macro_f1: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible boundary audit record."""
        return {
            "boundary": self.boundary.to_dict(),
            "interior": self.interior.to_dict(),
            "boundary_minus_interior_macro_f1": (
                self.boundary_minus_interior_macro_f1
            ),
        }


def boundary_classification_report(
    predictions: ArrayLike,
    targets: ArrayLike,
    boundary_mask: ArrayLike,
    *,
    num_classes: int,
    valid_mask: ArrayLike | None = None,
) -> BoundaryClassificationReport:
    """Evaluate boundary and interior pixels without changing class handling."""
    predicted = np.asarray(predictions)
    actual = np.asarray(targets)
    boundary = np.asarray(boundary_mask)
    if predicted.shape != actual.shape or boundary.shape != actual.shape:
        raise ValueError("Predictions, targets, and boundary_mask must share shape")
    if boundary.dtype != np.bool_:
        raise TypeError("boundary_mask must be boolean")
    if valid_mask is None:
        valid = np.ones(actual.shape, dtype=np.bool_)
    else:
        valid = np.asarray(valid_mask)
        if valid.shape != actual.shape or valid.dtype != np.bool_:
            raise TypeError("valid_mask must be boolean and match targets")
    boundary_selection = valid & boundary
    interior_selection = valid & ~boundary
    if not boundary_selection.any() or not interior_selection.any():
        raise ValueError("Boundary and interior selections must both be non-empty")
    boundary_report = classification_report(
        predicted[boundary_selection].reshape(-1),
        actual[boundary_selection].reshape(-1),
        num_classes=num_classes,
    )
    interior_report = classification_report(
        predicted[interior_selection].reshape(-1),
        actual[interior_selection].reshape(-1),
        num_classes=num_classes,
    )
    return BoundaryClassificationReport(
        boundary=boundary_report,
        interior=interior_report,
        boundary_minus_interior_macro_f1=(
            boundary_report.macro_f1 - interior_report.macro_f1
        ),
    )
