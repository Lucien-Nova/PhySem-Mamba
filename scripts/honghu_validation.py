"""Validation coordinates and boundary flags for HongHu."""

import numpy as np
from scipy.ndimage import binary_dilation


def balanced_validation_coordinates(
    labels: np.ndarray, mask: np.ndarray, *, per_class: int, seed: int
) -> np.ndarray:
    """Exact copy of the frozen training runner's coordinate algorithm."""
    rng = np.random.default_rng(seed)
    parts = []
    for class_id in range(1, int(labels.max()) + 1):
        candidates = np.argwhere(mask & (labels == class_id)).astype(np.int64)
        count = min(per_class, candidates.shape[0])
        parts.append(candidates[rng.choice(candidates.shape[0], count, replace=False)])
    return np.concatenate(parts)


def validation_boundary_mask(
    labels: np.ndarray, validation_mask: np.ndarray, coordinates: np.ndarray
) -> np.ndarray:
    """Build the frozen public-GT topology boundary at validation centers.

    The class-transition raster is computed from the public HongHu ground-truth
    map exactly like the original family runner's ``_boundary_flags`` helper.
    Split membership is never used while constructing it; only the already
    reconstructed validation centers are indexed for evaluation.  In
    particular, no official-test center enters the returned vector.
    """
    labels = np.asarray(labels)
    transition = np.zeros(labels.shape, dtype=np.bool_)
    transition[1:] |= labels[1:] != labels[:-1]
    transition[:-1] |= labels[:-1] != labels[1:]
    transition[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    transition[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    transition &= labels > 0
    transition = binary_dilation(
        transition, structure=np.ones((3, 3), dtype=np.bool_)
    )
    if not np.all(np.asarray(validation_mask, dtype=np.bool_)[
        coordinates[:, 0], coordinates[:, 1]
    ]):
        raise ValueError("Boundary evaluator received a non-validation coordinate")
    return np.ascontiguousarray(
        transition[coordinates[:, 0], coordinates[:, 1]], dtype=np.bool_
    )
