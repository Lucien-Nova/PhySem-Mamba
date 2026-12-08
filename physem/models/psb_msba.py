"""Pairwise semantic routing over already aligned multi-scale MSBA features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import nn


PairMode = Literal["gt_hard", "predicted_top2", "curriculum"]


@dataclass(frozen=True)
class ClassPairCurriculum:
    """Linear, deterministic transition from GT pairs to predicted pairs."""

    start_epoch: int
    end_epoch: int

    def __post_init__(self) -> None:
        if self.start_epoch < 0 or self.end_epoch < self.start_epoch:
            raise ValueError("Curriculum epochs must satisfy 0 <= start <= end")

    def mix_ratio(self, epoch: int) -> float:
        """Return zero before start and one at/after end."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if self.start_epoch == self.end_epoch:
            return float(epoch >= self.end_epoch)
        ratio = (epoch - self.start_epoch) / (self.end_epoch - self.start_epoch)
        return float(min(max(ratio, 0.0), 1.0))


@dataclass(frozen=True)
class PSBMSBAOutput:
    """Fused aligned features and all pair/routing values needed for audits."""

    fused_features: torch.Tensor
    scale_weights: torch.Tensor
    semantic_difference: torch.Tensor
    waveband_difference: torch.Tensor
    predicted_positive_ids: torch.Tensor
    predicted_negative_ids: torch.Tensor
    ground_truth_positive_ids: torch.Tensor | None
    ground_truth_negative_ids: torch.Tensor | None
    curriculum_ratio: float
    boundary_logits: torch.Tensor | None


class PairwiseSemanticMSBARouter(nn.Module):
    """Implement the execution-plan PSB-MSBA semantic scale router.

    The module deliberately assumes that the existing MSBA backbone has
    already projected every scale to the same tensor shape. It does not invent
    the missing original MSBA extraction or alignment logic. During evaluation
    it always uses predicted top-1/top-2 pairs, irrespective of the configured
    training pair mode, so ground-truth labels cannot enter inference.
    """

    def __init__(
        self,
        *,
        feature_dim: int,
        semantic_dim: int,
        waveband_pattern_dim: int,
        num_scales: int,
        hidden_dim: int = 128,
        pair_mode: PairMode = "curriculum",
        curriculum: ClassPairCurriculum | None = None,
        explicit_boundary_head: bool = False,
    ) -> None:
        super().__init__()
        if min(
            feature_dim,
            semantic_dim,
            waveband_pattern_dim,
            num_scales,
            hidden_dim,
        ) < 1:
            raise ValueError("PSB-MSBA dimensions must be positive")
        if pair_mode not in {"gt_hard", "predicted_top2", "curriculum"}:
            raise ValueError(f"Unsupported pair_mode: {pair_mode}")
        if pair_mode == "curriculum" and curriculum is None:
            raise ValueError("curriculum pair mode requires a curriculum schedule")
        self.feature_dim = int(feature_dim)
        self.semantic_dim = int(semantic_dim)
        self.waveband_pattern_dim = int(waveband_pattern_dim)
        self.num_scales = int(num_scales)
        self.pair_mode = pair_mode
        self.curriculum = curriculum
        self.explicit_boundary_head = bool(explicit_boundary_head)
        router_input = feature_dim + semantic_dim + waveband_pattern_dim
        self.router = nn.Sequential(
            nn.Linear(router_input, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_scales),
        )
        self.boundary_head = (
            nn.Sequential(
                nn.Linear(
                    2 * feature_dim + semantic_dim + waveband_pattern_dim,
                    hidden_dim,
                ),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
            if self.explicit_boundary_head
            else None
        )

    def forward(
        self,
        multi_scale_features: Sequence[torch.Tensor],
        *,
        class_embeddings: torch.Tensor,
        class_waveband_patterns: torch.Tensor,
        logits: torch.Tensor,
        targets: torch.Tensor | None = None,
        epoch: int | None = None,
        confusable_mask: torch.Tensor | None = None,
    ) -> PSBMSBAOutput:
        """Route aligned scales using GT, predicted, or curriculum class pairs."""
        stacked, pooled, scale_disagreement = self._validate_and_stack_features(
            multi_scale_features
        )
        batch_size = pooled.shape[0]
        num_classes = _validate_class_tensors(
            class_embeddings,
            class_waveband_patterns,
            logits,
            batch_size=batch_size,
            semantic_dim=self.semantic_dim,
            pattern_dim=self.waveband_pattern_dim,
            reference=pooled,
        )
        predicted_positive, predicted_negative = _predicted_top2(logits)
        predicted_semantic, predicted_waveband = _pair_differences(
            predicted_positive,
            predicted_negative,
            class_embeddings,
            class_waveband_patterns,
            reference=pooled,
        )

        ground_truth_positive: torch.Tensor | None = None
        ground_truth_negative: torch.Tensor | None = None
        ratio = 1.0
        if self.training and self.pair_mode in {"gt_hard", "curriculum"}:
            if targets is None:
                raise ValueError(f"{self.pair_mode} training requires targets")
            ground_truth_positive = _validate_targets(
                targets,
                batch_size=batch_size,
                num_classes=num_classes,
                device=logits.device,
            )
            ground_truth_negative = _hard_negative(
                logits,
                ground_truth_positive,
                confusable_mask=confusable_mask,
            )
            gt_semantic, gt_waveband = _pair_differences(
                ground_truth_positive,
                ground_truth_negative,
                class_embeddings,
                class_waveband_patterns,
                reference=pooled,
            )
            if self.pair_mode == "gt_hard":
                ratio = 0.0
            else:
                if epoch is None:
                    raise ValueError("curriculum training requires epoch")
                if self.curriculum is None:
                    raise RuntimeError("Missing curriculum schedule")
                ratio = self.curriculum.mix_ratio(epoch)
            semantic_difference = (
                (1.0 - ratio) * gt_semantic + ratio * predicted_semantic
            )
            waveband_difference = (
                (1.0 - ratio) * gt_waveband + ratio * predicted_waveband
            )
        else:
            semantic_difference = predicted_semantic
            waveband_difference = predicted_waveband

        router_input = torch.cat(
            (pooled, semantic_difference, waveband_difference), dim=-1
        )
        scale_weights = torch.softmax(self.router(router_input), dim=-1)
        weight_shape = (batch_size, self.num_scales) + (1,) * (stacked.ndim - 2)
        fused = (stacked * scale_weights.view(weight_shape)).sum(dim=1)
        boundary_logits = None
        if self.boundary_head is not None:
            boundary_input = torch.cat(
                (
                    pooled,
                    scale_disagreement,
                    semantic_difference,
                    waveband_difference,
                ),
                dim=-1,
            )
            boundary_logits = self.boundary_head(boundary_input).squeeze(-1)
        return PSBMSBAOutput(
            fused_features=fused,
            scale_weights=scale_weights,
            semantic_difference=semantic_difference,
            waveband_difference=waveband_difference,
            predicted_positive_ids=predicted_positive,
            predicted_negative_ids=predicted_negative,
            ground_truth_positive_ids=ground_truth_positive,
            ground_truth_negative_ids=ground_truth_negative,
            curriculum_ratio=ratio,
            boundary_logits=boundary_logits,
        )

    def _validate_and_stack_features(
        self, features: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(features) != self.num_scales:
            raise ValueError(f"Expected {self.num_scales} aligned feature scales")
        reference = features[0]
        if reference.ndim < 2 or reference.shape[0] < 1:
            raise ValueError("Features must have shape [batch, channels, ...]")
        if reference.shape[1] != self.feature_dim:
            raise ValueError("Feature channel dimension does not match feature_dim")
        if not torch.is_floating_point(reference):
            raise TypeError("Features must be floating point")
        for feature in features:
            if feature.shape != reference.shape:
                raise ValueError("All MSBA feature scales must already be aligned")
            if feature.device != reference.device or feature.dtype != reference.dtype:
                raise ValueError("All feature scales must share device and dtype")
            if not torch.isfinite(feature).all():
                raise ValueError("Features contain NaN or Inf")
        stacked = torch.stack(tuple(features), dim=1)
        if reference.ndim == 2:
            pooled = reference
            scale_pooled = stacked
        else:
            pooled = reference.mean(dim=tuple(range(2, reference.ndim)))
            scale_pooled = stacked.mean(dim=tuple(range(3, stacked.ndim)))
        scale_mean = scale_pooled.mean(dim=1, keepdim=True)
        disagreement = (scale_pooled - scale_mean).abs().mean(dim=1)
        return stacked, pooled, disagreement


def _validate_class_tensors(
    embeddings: torch.Tensor,
    patterns: torch.Tensor,
    logits: torch.Tensor,
    *,
    batch_size: int,
    semantic_dim: int,
    pattern_dim: int,
    reference: torch.Tensor,
) -> int:
    if embeddings.ndim != 2 or embeddings.shape[1] != semantic_dim:
        raise ValueError("class_embeddings must have shape [classes, semantic_dim]")
    num_classes = embeddings.shape[0]
    if num_classes < 2:
        raise ValueError("PSB-MSBA requires at least two classes")
    if patterns.shape != (num_classes, pattern_dim):
        raise ValueError(
            "class_waveband_patterns must have shape [classes, pattern_dim]"
        )
    if logits.shape != (batch_size, num_classes):
        raise ValueError("logits must have shape [batch, classes]")
    for name, tensor in (
        ("class_embeddings", embeddings),
        ("class_waveband_patterns", patterns),
        ("logits", logits),
    ):
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must be floating point")
        if tensor.device != reference.device:
            raise ValueError(f"{name} must be on the feature device")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains NaN or Inf")
    return num_classes


def _predicted_top2(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    indices = logits.topk(k=2, dim=-1).indices
    return indices[:, 0], indices[:, 1]


def _validate_targets(
    targets: torch.Tensor,
    *,
    batch_size: int,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    if targets.shape != (batch_size,):
        raise ValueError("targets must have shape [batch]")
    if targets.dtype == torch.bool or torch.is_floating_point(targets):
        raise TypeError("targets must contain integer class IDs")
    targets = targets.to(device=device, dtype=torch.long)
    if (targets < 0).any() or (targets >= num_classes).any():
        raise ValueError("targets contain out-of-range class IDs")
    return targets


def _hard_negative(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    confusable_mask: torch.Tensor | None,
) -> torch.Tensor:
    num_classes = logits.shape[1]
    if confusable_mask is None:
        allowed = torch.ones_like(logits, dtype=torch.bool)
        allowed.scatter_(1, targets.unsqueeze(-1), False)
    else:
        if confusable_mask.dtype != torch.bool or confusable_mask.shape != (
            num_classes,
            num_classes,
        ):
            raise ValueError("confusable_mask must be boolean [classes, classes]")
        allowed = confusable_mask.to(device=logits.device)[targets].clone()
        allowed.scatter_(1, targets.unsqueeze(-1), False)
        if not allowed.any(dim=-1).all():
            raise ValueError("Every target must have an allowed confusable class")
    return logits.masked_fill(~allowed, -torch.inf).argmax(dim=-1)


def _pair_differences(
    positive_ids: torch.Tensor,
    negative_ids: torch.Tensor,
    embeddings: torch.Tensor,
    patterns: torch.Tensor,
    *,
    reference: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = embeddings.to(dtype=reference.dtype)
    patterns = patterns.to(dtype=reference.dtype)
    semantic = embeddings[positive_ids] - embeddings[negative_ids]
    waveband = (patterns[positive_ids] - patterns[negative_ids]).abs()
    return semantic, waveband
