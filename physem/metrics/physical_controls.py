"""Execution-plan metrics with already frozen mathematical definitions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RelevantBandDeletionReport:
    """Relevant/random score drops and ``G_del`` from Section 11.3."""

    baseline_score: float
    relevant_deleted_score: float
    relevant_drop: float
    random_deleted_scores: tuple[float, ...]
    random_drop_mean: float
    random_drop_std: float
    deletion_gap: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible deletion control record."""
        return {
            "baseline_score": self.baseline_score,
            "relevant_deleted_score": self.relevant_deleted_score,
            "relevant_drop": self.relevant_drop,
            "random_deleted_scores": list(self.random_deleted_scores),
            "random_drop_mean": self.random_drop_mean,
            "random_drop_std": self.random_drop_std,
            "deletion_gap": self.deletion_gap,
            "random_repeats": len(self.random_deleted_scores),
        }


def relevant_band_deletion_gap(
    baseline_score: float,
    relevant_deleted_score: float,
    random_deleted_scores: Sequence[float],
    *,
    minimum_random_repeats: int = 30,
) -> RelevantBandDeletionReport:
    """Compute ``(base-relevant) - mean(base-random)`` with repeat auditing."""
    values = _finite_scores(
        [baseline_score, relevant_deleted_score, *random_deleted_scores]
    )
    baseline = values[0]
    relevant = values[1]
    random_scores = values[2:]
    if minimum_random_repeats < 1:
        raise ValueError("minimum_random_repeats must be positive")
    if len(random_scores) < minimum_random_repeats:
        raise ValueError(
            f"Relevant deletion control requires at least {minimum_random_repeats} "
            "random repeats"
        )
    relevant_drop = baseline - relevant
    random_drops = np.asarray(
        [baseline - score for score in random_scores], dtype=np.float64
    )
    random_mean = float(random_drops.mean())
    random_std = float(random_drops.std(ddof=1)) if len(random_drops) > 1 else 0.0
    return RelevantBandDeletionReport(
        baseline_score=baseline,
        relevant_deleted_score=relevant,
        relevant_drop=relevant_drop,
        random_deleted_scores=tuple(random_scores),
        random_drop_mean=random_mean,
        random_drop_std=random_std,
        deletion_gap=relevant_drop - random_mean,
    )


def attribute_swap_sensitivity(correct_score: float, swapped_score: float) -> float:
    """Compute ``S_swap = F1_correct - F1_swapped`` exactly as specified."""
    correct, swapped = _finite_scores([correct_score, swapped_score])
    return correct - swapped


def _finite_scores(values: Sequence[float]) -> list[float]:
    parsed: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Scores must be real numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Scores must be finite")
        parsed.append(number)
    return parsed
