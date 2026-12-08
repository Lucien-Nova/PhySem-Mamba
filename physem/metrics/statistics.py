"""Paired bootstrap, Wilcoxon, and effect-size audit for frozen conditions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class PairedComparisonReport:
    """Required Stage 11 paired statistics without best-run filtering."""

    pair_count: int
    candidate_mean: float
    candidate_std: float
    baseline_mean: float
    baseline_std: float
    mean_difference: float
    difference_std: float
    median_difference: float
    bootstrap_confidence_level: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    bootstrap_samples: int
    bootstrap_seed: int
    wilcoxon_statistic: float
    wilcoxon_p_value: float
    cohen_dz: float | None
    positive_pairs: int
    negative_pairs: int
    zero_pairs: int
    worst_difference: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible statistical audit record."""
        return self.__dict__.copy()


def paired_comparison(
    candidate_scores: Sequence[float],
    baseline_scores: Sequence[float],
    *,
    bootstrap_samples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 51001,
) -> PairedComparisonReport:
    """Compare exactly paired split/seed scores using a frozen bootstrap RNG."""
    candidate = _score_vector("candidate_scores", candidate_scores)
    baseline = _score_vector("baseline_scores", baseline_scores)
    if candidate.shape != baseline.shape:
        raise ValueError("Candidate and baseline scores must be exactly paired")
    if candidate.size < 2:
        raise ValueError("At least two paired scores are required")
    if isinstance(bootstrap_samples, bool) or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    difference = candidate - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, difference.size, size=(bootstrap_samples, difference.size)
    )
    bootstrap_means = difference[indices].mean(axis=1)
    tail = (1.0 - confidence_level) / 2.0
    ci_low, ci_high = np.quantile(bootstrap_means, [tail, 1.0 - tail])
    difference_std = float(difference.std(ddof=1))
    mean_difference = float(difference.mean())
    if np.all(difference == 0.0):
        statistic, p_value = 0.0, 1.0
    else:
        result = wilcoxon(difference, alternative="two-sided", zero_method="wilcox")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    cohen_dz: float | None
    if math.isclose(difference_std, 0.0, abs_tol=0.0):
        cohen_dz = None
    else:
        cohen_dz = mean_difference / difference_std
    return PairedComparisonReport(
        pair_count=int(difference.size),
        candidate_mean=float(candidate.mean()),
        candidate_std=float(candidate.std(ddof=1)),
        baseline_mean=float(baseline.mean()),
        baseline_std=float(baseline.std(ddof=1)),
        mean_difference=mean_difference,
        difference_std=difference_std,
        median_difference=float(np.median(difference)),
        bootstrap_confidence_level=float(confidence_level),
        bootstrap_ci_low=float(ci_low),
        bootstrap_ci_high=float(ci_high),
        bootstrap_samples=int(bootstrap_samples),
        bootstrap_seed=seed,
        wilcoxon_statistic=statistic,
        wilcoxon_p_value=p_value,
        cohen_dz=cohen_dz,
        positive_pairs=int((difference > 0).sum()),
        negative_pairs=int((difference < 0).sum()),
        zero_pairs=int((difference == 0).sum()),
        worst_difference=float(difference.min()),
    )


def _score_vector(name: str, values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError(f"{name} must contain real numbers")
    parsed = array.astype(np.float64)
    if not np.isfinite(parsed).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return parsed
