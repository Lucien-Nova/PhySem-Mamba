"""Review-constrained multiscale adapters for HongHu Table 14.

The module deliberately has no fine-class text/prototype input.  Its family
path is limited to four audited physical-group logits and four learned group
prototypes.  It can therefore be used when fine-label semantic routing is not
reviewed, while keeping 22-way classification in the visual classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import nn


HongHuT14Variant = Literal["bv", "bg", "be", "s1", "s3", "s5"]
HONGHU_T14_VARIANTS: tuple[HongHuT14Variant, ...] = (
    "bv", "bg", "be", "s1", "s3", "s5",
)
SCALE_BRANCH_MASKS: dict[str, tuple[bool, bool, bool]] = {
    "s1": (True, False, False),
    "s3": (False, True, False),
    "s5": (False, False, True),
}


@dataclass(frozen=True)
class FamilyBoundaryAdapterOutput:
    logits: torch.Tensor
    scale_weights: torch.Tensor
    physical_group_logits: torch.Tensor | None
    boundary_logits: torch.Tensor | None
    routed_features: torch.Tensor


class FamilyCompatibleMultiscaleAdapter(nn.Module):
    """Visual-only or four-group multiscale residual adapter."""

    def __init__(
        self,
        *,
        variant: HongHuT14Variant,
        feature_dim: int,
        num_classes: int,
        physical_group_count: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if variant not in {"bv", "bg", "be"}:
            raise ValueError("Adapter variant must be bv, bg, or be")
        if physical_group_count != 4:
            raise ValueError("HongHu adapter is frozen to four reviewed groups")
        self.variant = variant
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.physical_group_count = int(physical_group_count)
        self.uses_family_groups = variant in {"bg", "be"}
        self.has_explicit_boundary_head = variant == "be"

        family_width = feature_dim if self.uses_family_groups else 0
        router_width = 2 * feature_dim + family_width
        self.router = nn.Sequential(
            nn.LayerNorm(router_width),
            nn.Linear(router_width, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)
        self.residual_scale = nn.Parameter(torch.tensor(-2.1972246))
        if self.uses_family_groups:
            self.physical_group_head = nn.Linear(feature_dim, physical_group_count)
            self.group_prototypes = nn.Parameter(
                torch.empty(physical_group_count, feature_dim)
            )
            nn.init.normal_(self.group_prototypes, std=feature_dim ** -0.5)
        else:
            self.physical_group_head = None
            self.register_parameter("group_prototypes", None)
        if self.has_explicit_boundary_head:
            self.boundary_head = nn.Sequential(
                nn.LayerNorm(2 * feature_dim),
                nn.Linear(2 * feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.boundary_head = None

    def forward(
        self,
        multi_scale_features: Sequence[torch.Tensor],
        base_logits: torch.Tensor,
        spectral_features: torch.Tensor,
    ) -> FamilyBoundaryAdapterOutput:
        if len(multi_scale_features) != 3:
            raise ValueError("Family adapter requires aligned 1/3/5 features")
        pooled = torch.stack(
            [self._pool(feature) for feature in multi_scale_features], dim=1
        )
        if pooled.shape[0] != base_logits.shape[0] or pooled.shape[2] != self.feature_dim:
            raise ValueError("Visual multiscale feature shape is incompatible")
        visual_mean = pooled.mean(dim=1)
        disagreement = (pooled - visual_mean.unsqueeze(1)).abs().mean(dim=1)
        group_logits = None
        router_parts = [visual_mean, disagreement]
        if self.uses_family_groups:
            if self.physical_group_head is None or self.group_prototypes is None:
                raise RuntimeError("Four-group modules are missing")
            group_logits = self.physical_group_head(spectral_features)
            group_context = torch.softmax(group_logits, dim=-1) @ self.group_prototypes
            router_parts.append(group_context)
        else:
            group_context = visual_mean.new_zeros(visual_mean.shape)
        scale_weights = torch.softmax(self.router(torch.cat(router_parts, dim=-1)), dim=-1)
        routed = (pooled * scale_weights.unsqueeze(-1)).sum(dim=1)
        correction = self.classifier(routed)
        logits = base_logits + torch.sigmoid(self.residual_scale) * correction
        boundary_logits = None
        if self.boundary_head is not None:
            boundary_logits = self.boundary_head(
                torch.cat((disagreement, group_context), dim=-1)
            ).squeeze(-1)
        return FamilyBoundaryAdapterOutput(
            logits=logits,
            scale_weights=scale_weights,
            physical_group_logits=group_logits,
            boundary_logits=boundary_logits,
            routed_features=routed,
        )

    @staticmethod
    def _pool(feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 4:
            raise ValueError("Multiscale feature must be [N,D,H,W]")
        return feature.mean(dim=(2, 3))
