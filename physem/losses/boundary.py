"""Deterministic class-boundary masks and masked classification loss."""

from __future__ import annotations

from typing import Literal

import torch
from torch.nn import functional as F


def class_boundary_mask(
    labels: torch.Tensor,
    *,
    width: int,
    connectivity: Literal[4, 8] = 4,
    background_id: int | None = None,
    include_background_boundaries: bool = True,
) -> torch.Tensor:
    """Return a boolean 1/3/5-style band around class transitions.

    A width-one mask marks both pixels adjacent to a transition. Larger odd
    widths apply symmetric Chebyshev dilation with radius ``(width - 1) / 2``.
    Setting ``include_background_boundaries=False`` requires a concrete
    ``background_id`` and keeps only transitions between foreground classes.
    """
    if labels.ndim not in {2, 3}:
        raise ValueError("labels must have shape [height, width] or [batch, height, width]")
    if labels.dtype == torch.bool or torch.is_floating_point(labels):
        raise TypeError("labels must contain integer class IDs")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1 or width % 2 == 0:
        raise ValueError("width must be a positive odd integer")
    if connectivity not in {4, 8}:
        raise ValueError("connectivity must be 4 or 8")
    if not include_background_boundaries and background_id is None:
        raise ValueError(
            "background_id is required when background boundaries are excluded"
        )
    unbatched = labels.ndim == 2
    batched = labels.unsqueeze(0) if unbatched else labels
    boundary = torch.zeros_like(batched, dtype=torch.bool)

    _mark_transition(
        boundary[:, 1:, :],
        boundary[:, :-1, :],
        batched[:, 1:, :],
        batched[:, :-1, :],
        background_id=background_id,
        include_background_boundaries=include_background_boundaries,
    )
    _mark_transition(
        boundary[:, :, 1:],
        boundary[:, :, :-1],
        batched[:, :, 1:],
        batched[:, :, :-1],
        background_id=background_id,
        include_background_boundaries=include_background_boundaries,
    )
    if connectivity == 8:
        _mark_transition(
            boundary[:, 1:, 1:],
            boundary[:, :-1, :-1],
            batched[:, 1:, 1:],
            batched[:, :-1, :-1],
            background_id=background_id,
            include_background_boundaries=include_background_boundaries,
        )
        _mark_transition(
            boundary[:, 1:, :-1],
            boundary[:, :-1, 1:],
            batched[:, 1:, :-1],
            batched[:, :-1, 1:],
            background_id=background_id,
            include_background_boundaries=include_background_boundaries,
        )
    radius = (width - 1) // 2
    if radius:
        kernel = 2 * radius + 1
        boundary = F.max_pool2d(
            boundary.unsqueeze(1).float(),
            kernel_size=kernel,
            stride=1,
            padding=radius,
        ).squeeze(1).bool()
    return boundary[0] if unbatched else boundary


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute cross-entropy on selected pixels or differentiable exact zero."""
    if logits.ndim < 3:
        raise ValueError("logits must have shape [batch, classes, ...]")
    expected_shape = (logits.shape[0],) + tuple(logits.shape[2:])
    if targets.shape != expected_shape or mask.shape != expected_shape:
        raise ValueError("targets and mask must match logits batch/spatial dimensions")
    if targets.dtype == torch.bool or torch.is_floating_point(targets):
        raise TypeError("targets must contain integer class IDs")
    if mask.dtype != torch.bool:
        raise TypeError("mask must be boolean")
    if targets.device != logits.device or mask.device != logits.device:
        raise ValueError("logits, targets, and mask must share a device")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contains NaN or Inf")
    selected_targets = targets[mask]
    if selected_targets.numel() == 0:
        return logits.sum() * 0.0
    num_classes = logits.shape[1]
    if (selected_targets < 0).any() or (selected_targets >= num_classes).any():
        raise ValueError("Selected targets contain out-of-range class IDs")
    selected_logits = logits.movedim(1, -1)[mask]
    weights = None
    if class_weights is not None:
        if class_weights.shape != (num_classes,):
            raise ValueError("class_weights must have shape [classes]")
        weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("class_weights must be finite and non-negative")
    return F.cross_entropy(selected_logits, selected_targets.long(), weight=weights)


def _mark_transition(
    first_boundary: torch.Tensor,
    second_boundary: torch.Tensor,
    first_labels: torch.Tensor,
    second_labels: torch.Tensor,
    *,
    background_id: int | None,
    include_background_boundaries: bool,
) -> None:
    transition = first_labels != second_labels
    if not include_background_boundaries:
        transition = transition & (first_labels != background_id) & (
            second_labels != background_id
        )
    first_boundary |= transition
    second_boundary |= transition
