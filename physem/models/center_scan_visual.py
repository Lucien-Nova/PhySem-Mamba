"""Clean-room center-out spatial Mamba backbone with aligned MSBA scales."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
from torch import nn

from physem.baselines.dsformer import DSFormerBaseline
from physem.models.native_delta_mamba import NativeDeltaHookMambaBlock
from physem.models.paper_centermamba import (
    PaperCenterMamba,
    PaperNormalization,
    PaperScanBackend,
    PaperSpatialScanMode,
)
from physem.models.reference_ssm import ReferenceSelectiveStateSpaceBlock


SpatialScanBackend = Literal["reference", "native_mamba"]


@dataclass(frozen=True)
class CenterScanVisualOutput:
    """Visual predictions and spatially aligned multi-scale feature maps."""

    preliminary_logits: torch.Tensor
    pooled_features: torch.Tensor
    multi_scale_features: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class DualExpertVisualOutput:
    """Separate token and center-scan evidence before expert fusion."""

    token_logits: torch.Tensor
    token_features: torch.Tensor
    center_logits: torch.Tensor
    center_features: torch.Tensor
    multi_scale_features: tuple[torch.Tensor, ...]


def center_out_spiral_indices(patch_size: int) -> torch.Tensor:
    """Return flattened indices in deterministic clockwise center-out order."""
    if isinstance(patch_size, bool) or not isinstance(patch_size, int):
        raise TypeError("patch_size must be an integer")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    row = column = patch_size // 2
    coordinates = [(row, column)]
    directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
    step_length = 1
    direction_index = 0
    while len(coordinates) < patch_size * patch_size:
        for _ in range(2):
            delta_row, delta_column = directions[direction_index % 4]
            for _ in range(step_length):
                row += delta_row
                column += delta_column
                if 0 <= row < patch_size and 0 <= column < patch_size:
                    coordinates.append((row, column))
                    if len(coordinates) == patch_size * patch_size:
                        break
            direction_index += 1
            if len(coordinates) == patch_size * patch_size:
                break
        step_length += 1
    return torch.tensor(
        [row_index * patch_size + column_index for row_index, column_index in coordinates],
        dtype=torch.long,
    )


class CleanRoomCenterScanVisualBackbone(nn.Module):
    """Center-out bidirectional spatial Mamba with 1/3/5-style scales.

    This implementation is derived from the public architectural description,
    not copied from the unlicensed CenterMamba repository. It is therefore an
    internal clean-room research backbone, not an official reproduction claim.
    """

    def __init__(
        self,
        *,
        in_bands: int,
        patch_size: int,
        d_model: int,
        num_classes: int,
        scale_kernels: Sequence[int] = (1, 3, 5),
        num_scan_layers: int = 1,
        scan_backend: SpatialScanBackend = "reference",
        dropout: float = 0.0,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
    ) -> None:
        super().__init__()
        if min(in_bands, d_model, num_classes, num_scan_layers) < 1:
            raise ValueError("Visual backbone dimensions must be positive")
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd integer")
        kernels = tuple(int(kernel) for kernel in scale_kernels)
        if not kernels or any(kernel < 1 or kernel % 2 == 0 for kernel in kernels):
            raise ValueError("scale_kernels must contain positive odd integers")
        if len(set(kernels)) != len(kernels):
            raise ValueError("scale_kernels must be unique")
        if scan_backend not in {"reference", "native_mamba"}:
            raise ValueError(f"Unsupported spatial scan backend: {scan_backend}")
        self.in_bands = int(in_bands)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)
        self.scale_kernels = kernels
        self.scan_backend = scan_backend
        self.stem = nn.Sequential(
            nn.Conv2d(in_bands, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(1, d_model),
            nn.GELU(),
        )
        self.scale_extractors = nn.ModuleList(
            _MultiScaleExtractor(d_model, kernel) for kernel in kernels
        )
        self.forward_scans = nn.ModuleList(
            nn.ModuleList(
                _make_scan_block(
                    scan_backend,
                    d_model=d_model,
                    dropout=dropout,
                    mamba_d_state=mamba_d_state,
                    mamba_d_conv=mamba_d_conv,
                    mamba_expand=mamba_expand,
                )
                for _ in range(num_scan_layers)
            )
            for _ in kernels
        )
        self.reverse_scans = nn.ModuleList(
            nn.ModuleList(
                _make_scan_block(
                    scan_backend,
                    d_model=d_model,
                    dropout=dropout,
                    mamba_d_state=mamba_d_state,
                    mamba_d_conv=mamba_d_conv,
                    mamba_expand=mamba_expand,
                )
                for _ in range(num_scan_layers)
            )
            for _ in kernels
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(kernels)))
        self.final_normalization = nn.LayerNorm(d_model)
        self.preliminary_head = nn.Linear(d_model, num_classes)
        self.register_buffer(
            "spiral_indices",
            center_out_spiral_indices(patch_size),
            persistent=True,
        )

    def forward(self, patches: torch.Tensor) -> CenterScanVisualOutput:
        """Encode one fixed-band hyperspectral patch batch."""
        if patches.ndim != 4:
            raise ValueError("patches must have shape [batch, bands, height, width]")
        if patches.shape[1:] != (
            self.in_bands,
            self.patch_size,
            self.patch_size,
        ):
            raise ValueError(
                "Patch shape does not match configured bands and spatial size"
            )
        if not torch.is_floating_point(patches):
            raise TypeError("patches must be floating point")
        if not torch.isfinite(patches).all():
            raise ValueError("patches contains NaN or Inf")
        stem_features = self.stem(patches)
        aligned_scales = tuple(
            self._scan_scale(extractor(stem_features), forward, reverse)
            for extractor, forward, reverse in zip(
                self.scale_extractors, self.forward_scans, self.reverse_scans
            )
        )
        weights = torch.softmax(self.scale_logits, dim=0)
        fused = sum(
            weight * feature for weight, feature in zip(weights, aligned_scales)
        )
        pooled = self.final_normalization(fused.mean(dim=(2, 3)))
        return CenterScanVisualOutput(
            preliminary_logits=self.preliminary_head(pooled),
            pooled_features=pooled,
            multi_scale_features=aligned_scales,
        )

    def _scan_scale(
        self,
        feature_map: torch.Tensor,
        forward_blocks: nn.ModuleList,
        reverse_blocks: nn.ModuleList,
    ) -> torch.Tensor:
        batch_size, channels, height, width = feature_map.shape
        flattened = feature_map.flatten(start_dim=2).transpose(1, 2)
        order = self.spiral_indices
        forward_tokens = flattened.index_select(1, order)
        reverse_tokens = torch.flip(forward_tokens, dims=(1,))
        for block in forward_blocks:
            forward_tokens = block(forward_tokens).tokens
        for block in reverse_blocks:
            reverse_tokens = block(reverse_tokens).tokens
        reverse_tokens = torch.flip(reverse_tokens, dims=(1,))
        scanned = 0.5 * (forward_tokens + reverse_tokens)
        restored = scanned.new_zeros(scanned.shape).index_copy(1, order, scanned)
        return restored.transpose(1, 2).reshape(batch_size, channels, height, width)


class PaperCenterMambaVisualBackbone(nn.Module):
    """Adapt the parameter-matched paper backbone to the PhySem visual API.

    The MSCM 1/3/5 branches remain spatially aligned and are exposed directly
    to PSB/MSBA. The paper classifier supplies the preliminary class logits
    used for target-free semantic attribute selection.
    """

    def __init__(
        self,
        *,
        in_bands: int,
        patch_size: int,
        d_model: int,
        num_classes: int,
        scan_backend: PaperScanBackend,
        spatial_scan_mode: PaperSpatialScanMode = "center",
        spectral_group_width: int = 8,
        fusion_reduction: int = 2,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 3,
        mamba_expand: int = 1,
        normalization: PaperNormalization = "batch",
        stem_normalization: PaperNormalization | None = None,
        context_normalization: PaperNormalization | None = None,
        context_branch_mask: tuple[bool, bool, bool] = (True, True, True),
    ) -> None:
        super().__init__()
        self.model = PaperCenterMamba(
            in_bands=in_bands,
            num_classes=num_classes,
            patch_size=patch_size,
            hidden_dim=d_model,
            spectral_group_width=spectral_group_width,
            fusion_reduction=fusion_reduction,
            scan_backend=scan_backend,
            spatial_scan_mode=spatial_scan_mode,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            normalization=normalization,
            stem_normalization=stem_normalization,
            context_normalization=context_normalization,
            context_branch_mask=context_branch_mask,
        )

    @property
    def stem(self) -> nn.Module:
        """Expose the visual stem for shared gradient/provenance audits."""
        return self.model.stem

    def forward(self, patches: torch.Tensor) -> CenterScanVisualOutput:
        output = self.model(patches)
        return CenterScanVisualOutput(
            preliminary_logits=output.logits,
            pooled_features=output.pooled_features,
            multi_scale_features=output.multi_scale_features,
        )


class PaperCenterMambaDSFormerHybridVisualBackbone(nn.Module):
    """CenterMamba plus a train-center-PCA DSFormer robustness expert.

    DSFormer consumes exactly the leading 30 components of the frozen PCA64
    visual view. CenterMamba retains all PCA components and remains the source
    of aligned 1/3/5 feature maps for PSB-MSBA. Zero-initialized scalar gates
    make the robust expert the initial classifier while allowing CenterMamba
    evidence to enter during training without an abrupt logit replacement.
    """

    def __init__(
        self,
        *,
        in_bands: int,
        patch_size: int,
        d_model: int,
        num_classes: int,
        scan_backend: PaperScanBackend,
        spatial_scan_mode: PaperSpatialScanMode = "center",
        spectral_group_width: int = 8,
        fusion_reduction: int = 2,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 3,
        mamba_expand: int = 1,
        normalization: PaperNormalization = "batch",
        stem_normalization: PaperNormalization | None = None,
        context_normalization: PaperNormalization | None = None,
        context_branch_mask: tuple[bool, bool, bool] = (True, True, True),
        robust_embed_dim: int = 128,
        robust_depth: int = 6,
        robust_heads: int = 8,
        robust_kernel_size: int = 3,
        robust_keep_ratio: float = 0.4,
        robust_group_num: int = 4,
    ) -> None:
        super().__init__()
        if in_bands < 30:
            raise ValueError("Hybrid robustness expert requires at least 30 PCA components")
        self.in_bands = int(in_bands)
        self.patch_size = int(patch_size)
        self.center_expert = PaperCenterMambaVisualBackbone(
            in_bands=in_bands,
            patch_size=patch_size,
            d_model=d_model,
            num_classes=num_classes,
            scan_backend=scan_backend,
            spatial_scan_mode=spatial_scan_mode,
            spectral_group_width=spectral_group_width,
            fusion_reduction=fusion_reduction,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            normalization=normalization,
            stem_normalization=stem_normalization,
            context_normalization=context_normalization,
            context_branch_mask=context_branch_mask,
        )
        self.robust_expert = DSFormerBaseline(
            input_bands=30,
            num_classes=num_classes,
            patch_size=patch_size,
            embed_dim=robust_embed_dim,
            internal_patch=2,
            depth=robust_depth,
            heads=robust_heads,
            kernel_size=robust_kernel_size,
            keep_ratio=robust_keep_ratio,
            group_num=robust_group_num,
        )
        self.robust_feature_projection = nn.Sequential(
            nn.Linear(robust_embed_dim, d_model, bias=False),
            nn.LayerNorm(d_model),
        )
        self.center_feature_scale = nn.Parameter(torch.zeros(()))
        self.center_logit_scale = nn.Parameter(torch.zeros(()))

    @property
    def stem(self) -> nn.Module:
        return self.center_expert.stem

    def forward(self, patches: torch.Tensor) -> CenterScanVisualOutput:
        experts = self.forward_experts(patches)
        pooled = experts.token_features + torch.tanh(
            self.center_feature_scale
        ) * experts.center_features
        logits = experts.token_logits + torch.tanh(self.center_logit_scale) * (
            experts.center_logits - experts.token_logits
        )
        return CenterScanVisualOutput(
            preliminary_logits=logits,
            pooled_features=pooled,
            multi_scale_features=experts.multi_scale_features,
        )

    def forward_experts(self, patches: torch.Tensor) -> DualExpertVisualOutput:
        """Return both expert representations without applying fusion gates."""
        if patches.ndim != 4 or patches.shape[1:] != (
            self.in_bands,
            self.patch_size,
            self.patch_size,
        ):
            raise ValueError("Hybrid visual patch shape does not match configuration")
        center = self.center_expert(patches)
        robust_features = self.robust_expert.forward_features(patches[:, :30])
        robust_logits = self.robust_expert.head(robust_features)
        return DualExpertVisualOutput(
            token_logits=robust_logits,
            token_features=self.robust_feature_projection(robust_features),
            center_logits=center.preliminary_logits,
            center_features=center.pooled_features,
            multi_scale_features=center.multi_scale_features,
        )


class _MultiScaleExtractor(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.GELU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.layers(features)


def _make_scan_block(
    backend: SpatialScanBackend,
    *,
    d_model: int,
    dropout: float,
    mamba_d_state: int,
    mamba_d_conv: int,
    mamba_expand: int,
) -> nn.Module:
    if backend == "reference":
        return ReferenceSelectiveStateSpaceBlock(d_model, dropout=dropout)
    return NativeDeltaHookMambaBlock(
        d_model,
        d_state=mamba_d_state,
        d_conv=mamba_d_conv,
        expand=mamba_expand,
        dropout=dropout,
    )
