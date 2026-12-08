"""Evaluation metrics."""

from physem.metrics.classification import (
    ClassificationReport,
    accuracy,
    classification_report,
    macro_f1,
)
from physem.metrics.boundary import (
    BoundaryClassificationReport,
    boundary_classification_report,
)
from physem.metrics.physical_controls import (
    RelevantBandDeletionReport,
    attribute_swap_sensitivity,
    relevant_band_deletion_gap,
)
from physem.metrics.statistics import PairedComparisonReport, paired_comparison

__all__ = [
    "ClassificationReport",
    "accuracy",
    "classification_report",
    "macro_f1",
    "BoundaryClassificationReport",
    "boundary_classification_report",
    "RelevantBandDeletionReport",
    "attribute_swap_sensitivity",
    "relevant_band_deletion_gap",
    "PairedComparisonReport",
    "paired_comparison",
]
