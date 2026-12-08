"""Dependency-light classification metrics used by the Stage 0 evaluator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch


def accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute classification accuracy."""
    if predictions.shape != targets.shape:
        raise ValueError("Predictions and targets must have the same shape")
    return float((predictions == targets).float().mean().item())


def macro_f1(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> float:
    """Compute unweighted per-class F1 including absent classes as zero."""
    scores: list[torch.Tensor] = []
    for class_id in range(num_classes):
        predicted = predictions == class_id
        actual = targets == class_id
        true_positive = (predicted & actual).sum().float()
        false_positive = (predicted & ~actual).sum().float()
        false_negative = (~predicted & actual).sum().float()
        denominator = 2 * true_positive + false_positive + false_negative
        score = torch.where(
            denominator > 0,
            2 * true_positive / denominator,
            torch.zeros_like(denominator),
        )
        scores.append(score)
    return float(torch.stack(scores).mean().item())


@dataclass(frozen=True)
class ClassificationReport:
    """Auditable multiclass metrics and confusion matrix."""

    overall_accuracy: float
    average_accuracy: float
    macro_f1: float
    kappa: float
    per_class_accuracy: tuple[float, ...]
    per_class_f1: tuple[float, ...]
    confusion_matrix: NDArray[np.int64]
    sample_count: int

    @property
    def balanced_accuracy(self) -> float:
        """Return balanced accuracy, identical to mean per-class recall."""
        return self.average_accuracy

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible metric record."""
        return {
            "overall_accuracy": self.overall_accuracy,
            "average_accuracy": self.average_accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "macro_f1": self.macro_f1,
            "kappa": self.kappa,
            "per_class_accuracy": list(self.per_class_accuracy),
            "per_class_f1": list(self.per_class_f1),
            "confusion_matrix": self.confusion_matrix.tolist(),
            "sample_count": self.sample_count,
        }


def classification_report(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_classes: int,
) -> ClassificationReport:
    """Compute OA, AA, macro-F1, kappa, and a fixed-size confusion matrix."""
    predicted = np.asarray(predictions)
    actual = np.asarray(targets)
    if predicted.shape != actual.shape or predicted.ndim != 1:
        raise ValueError("Predictions and targets must be one-dimensional with equal shape")
    if predicted.size < 1:
        raise ValueError("At least one prediction is required")
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if not np.issubdtype(predicted.dtype, np.integer) or not np.issubdtype(
        actual.dtype, np.integer
    ):
        raise TypeError("Predictions and targets must use integer dtypes")
    if (
        int(predicted.min()) < 0
        or int(actual.min()) < 0
        or int(predicted.max()) >= num_classes
        or int(actual.max()) >= num_classes
    ):
        raise ValueError("Predictions or targets contain out-of-range class IDs")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (actual, predicted), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    actual_count = confusion.sum(axis=1).astype(np.float64)
    predicted_count = confusion.sum(axis=0).astype(np.float64)
    per_class_recall = np.divide(
        true_positive,
        actual_count,
        out=np.zeros_like(true_positive),
        where=actual_count > 0,
    )
    f1_denominator = actual_count + predicted_count
    per_class_f1 = np.divide(
        2.0 * true_positive,
        f1_denominator,
        out=np.zeros_like(true_positive),
        where=f1_denominator > 0,
    )
    sample_count = int(predicted.size)
    overall = float(true_positive.sum() / sample_count)
    expected = float(actual_count @ predicted_count / (sample_count * sample_count))
    kappa_value = 0.0 if np.isclose(expected, 1.0) else (overall - expected) / (1.0 - expected)
    return ClassificationReport(
        overall_accuracy=overall,
        average_accuracy=float(per_class_recall.mean()),
        macro_f1=float(per_class_f1.mean()),
        kappa=float(kappa_value),
        per_class_accuracy=tuple(float(value) for value in per_class_recall),
        per_class_f1=tuple(float(value) for value in per_class_f1),
        confusion_matrix=confusion,
        sample_count=sample_count,
    )
