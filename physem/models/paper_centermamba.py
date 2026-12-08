"""Independent implementation of the CenterMamba architecture in the paper.

This module follows equations (9)--(21) and Algorithm 1 in Zhang et al.
(2025).  It does not copy source code from the authors' unlicensed repository.
Details absent from the paper are exposed as constructor arguments instead of
being presented as author-specified settings.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from physem.models.reference_ssm import ReferenceSelectiveStateSpaceBlock

try:
    from mamba_ssm.ops.selective_scan_interface import (
        selective_scan_fn as _selective_scan_fn,
    )
except (ImportError, OSError) as _mamba_import_error:
    _selective_scan_fn = None
    _MAMBA_IMPORT_ERROR: BaseException | None = _mamba_import_error
else:
    _MAMBA_IMPORT_ERROR = None


PaperScanBackend = Literal["reference", "native_mamba"]
PaperSpatialScanMode = Literal["center", "cross", "omnidirectional"]
PaperNormalization = Literal["batch", "group", "hybrid"]


@dataclass(frozen=True)
class PaperCenterMambaOutput:
    """Classifier output and intermediate features needed for auditing."""

    logits: torch.Tensor
    pooled_features: torch.Tensor
    spatial_features: torch.Tensor
    spectral_features: torch.Tensor
    fused_features: torch.Tensor
    contextual_features: torch.Tensor
    multi_scale_features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def paper_spiral_indices(height: int, width: int | None = None) -> torch.Tensor:
    """Reproduce the outer-to-inner spiral specified by paper Algorithm 1."""
    if isinstance(height, bool) or not isinstance(height, int):
        raise TypeError("height must be an integer")
    width = height if width is None else width
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an integer")
    if height < 1 or width < 1:
        raise ValueError("spiral dimensions must be positive")

    top, bottom = 0, height - 1
    left, right = 0, width - 1
    coordinates: list[tuple[int, int]] = []
    while top <= bottom and left <= right:
        coordinates.extend((top, column) for column in range(left, right + 1))
        top += 1
        coordinates.extend((row, right) for row in range(top, bottom + 1))
        right -= 1
        if top <= bottom:
            coordinates.extend(
                (bottom, column) for column in range(right, left - 1, -1)
            )
            bottom -= 1
        if left <= right:
            coordinates.extend(
                (row, left) for row in range(bottom, top - 1, -1)
            )
            left += 1
    return torch.tensor(
        [row * width + column for row, column in coordinates],
        dtype=torch.long,
    )


def paper_spatial_scan_indices(
    height: int,
    width: int | None = None,
    *,
    mode: PaperSpatialScanMode = "center",
) -> tuple[torch.Tensor, ...]:
    """Build the scan paths compared in CenterMamba Table 10.

    ``center`` follows paper Algorithm 1 and its transposed path. ``cross``
    uses horizontal and vertical raster paths in both directions. The
    ``omnidirectional`` mode adds the two cyclic diagonal families and their
    reverse paths, giving the published 2/4/8 direction comparison without
    changing any other module.
    """
    if isinstance(height, bool) or not isinstance(height, int):
        raise TypeError("height must be an integer")
    width = height if width is None else width
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an integer")
    if height < 1 or width < 1:
        raise ValueError("scan dimensions must be positive")
    if mode not in {"center", "cross", "omnidirectional"}:
        raise ValueError(f"Unsupported spatial scan mode: {mode}")

    if mode == "center":
        if height != width:
            raise ValueError("center scan requires a square spatial patch")
        primary = paper_spiral_indices(height, width)
        rows = torch.div(primary, width, rounding_mode="floor")
        columns = primary.remainder(width)
        return primary, columns * width + rows

    row_major = torch.arange(height * width, dtype=torch.long)
    column_major = torch.tensor(
        [row * width + column for column in range(width) for row in range(height)],
        dtype=torch.long,
    )
    cross = (
        row_major,
        column_major,
        torch.flip(row_major, dims=(0,)),
        torch.flip(column_major, dims=(0,)),
    )
    if mode == "cross":
        return cross
    if height != width:
        raise ValueError("omnidirectional scan requires a square spatial patch")

    diagonal = torch.tensor(
        [
            row * width + ((row + offset) % width)
            for offset in range(width)
            for row in range(height)
        ],
        dtype=torch.long,
    )
    anti_diagonal = torch.tensor(
        [
            row * width + ((offset - row) % width)
            for offset in range(width)
            for row in range(height)
        ],
        dtype=torch.long,
    )
    return cross + (
        diagonal,
        anti_diagonal,
        torch.flip(diagonal, dims=(0,)),
        torch.flip(anti_diagonal, dims=(0,)),
    )


class PaperCenterMamba(nn.Module):
    """Paper-faithful SpaSMM + SpeSMM + SFFM + MSCM patch classifier."""

    def __init__(
        self,
        *,
        in_bands: int,
        num_classes: int,
        patch_size: int,
        hidden_dim: int = 64,
        spectral_group_width: int = 8,
        fusion_reduction: int = 2,
        scan_backend: PaperScanBackend = "native_mamba",
        spatial_scan_mode: PaperSpatialScanMode = "center",
        d_state: int = 16,
        d_conv: int = 3,
        expand: int = 1,
        normalization: PaperNormalization = "batch",
        stem_normalization: PaperNormalization | None = None,
        context_normalization: PaperNormalization | None = None,
        context_branch_mask: tuple[bool, bool, bool] = (True, True, True),
    ) -> None:
        super().__init__()
        values = (
            in_bands,
            num_classes,
            patch_size,
            hidden_dim,
            spectral_group_width,
            fusion_reduction,
            d_state,
            d_conv,
            expand,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("CenterMamba dimensions must be integers")
        if min(values) < 1:
            raise ValueError("CenterMamba dimensions must be positive")
        if patch_size % 2 == 0:
            raise ValueError("patch_size must be odd")
        if hidden_dim % spectral_group_width != 0:
            raise ValueError("hidden_dim must be divisible by spectral_group_width")
        if hidden_dim % fusion_reduction != 0:
            raise ValueError("hidden_dim must be divisible by fusion_reduction")
        if scan_backend not in {"reference", "native_mamba"}:
            raise ValueError(f"Unsupported scan backend: {scan_backend}")
        if spatial_scan_mode not in {"center", "cross", "omnidirectional"}:
            raise ValueError(
                f"Unsupported spatial scan mode: {spatial_scan_mode}"
            )
        if normalization not in {"batch", "group", "hybrid"}:
            raise ValueError(f"Unsupported normalization: {normalization}")
        for name, value in (
            ("stem_normalization", stem_normalization),
            ("context_normalization", context_normalization),
        ):
            if value is not None and value not in {"batch", "group", "hybrid"}:
                raise ValueError(f"Unsupported {name}: {value}")

        self.in_bands = in_bands
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.scan_backend = scan_backend
        self.spatial_scan_mode = spatial_scan_mode
        self.normalization = normalization
        self.stem_normalization = stem_normalization or normalization
        self.context_normalization = context_normalization or normalization
        self.stem = nn.Sequential(
            nn.Conv2d(in_bands, hidden_dim, kernel_size=1, bias=True),
            _normalization_2d(hidden_dim, self.stem_normalization),
            nn.SiLU(),
        )
        scan_kwargs = {
            "backend": scan_backend,
            "d_state": d_state,
            "d_conv": d_conv,
            "expand": expand,
        }
        self.spatial_module = _SpatialCentricScanModule(
            hidden_dim,
            patch_size=patch_size,
            scan_mode=spatial_scan_mode,
            **scan_kwargs,
        )
        self.spectral_module = _SpectralBidirectionalScanModule(
            hidden_dim,
            group_width=spectral_group_width,
            **scan_kwargs,
        )
        self.fusion = _SpatialSpectralFusion(
            hidden_dim,
            reduction=fusion_reduction,
        )
        self.context = _MultiScaleSpatialContext(
            hidden_dim,
            normalization=self.context_normalization,
            branch_mask=context_branch_mask,
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, patches: torch.Tensor) -> PaperCenterMambaOutput:
        """Classify floating point patches shaped ``[N, B, P, P]``."""
        expected = (self.in_bands, self.patch_size, self.patch_size)
        if patches.ndim != 4 or tuple(patches.shape[1:]) != expected:
            raise ValueError(f"patches must have shape [batch, {expected}]")
        if not torch.is_floating_point(patches):
            raise TypeError("patches must be floating point")
        if not torch.isfinite(patches).all():
            raise ValueError("patches contain NaN or Inf")
        shallow = self.stem(patches)
        spatial = self.spatial_module(shallow)
        spectral = self.spectral_module(shallow)
        fused = self.fusion(spatial, spectral)
        contextual, multi_scale = self.context.forward_with_scales(fused)
        pooled = contextual.mean(dim=(2, 3))
        return PaperCenterMambaOutput(
            logits=self.classifier(pooled),
            pooled_features=pooled,
            spatial_features=spatial,
            spectral_features=spectral,
            fused_features=fused,
            contextual_features=contextual,
            multi_scale_features=multi_scale,
        )


class _SpatialCentricScanModule(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        patch_size: int,
        scan_mode: PaperSpatialScanMode,
        backend: PaperScanBackend,
        d_state: int,
        d_conv: int,
        expand: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.scan_mode = scan_mode
        self.skip_filter = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=True)
        self.input_projection = nn.Linear(channels, channels, bias=False)
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=True,
        )
        orders = paper_spatial_scan_indices(patch_size, mode=scan_mode)
        self.scan = _BidirectionalSelectiveScan(
            channels,
            backend=backend,
            d_state=d_state,
            direction_count=len(orders),
        )
        self.output_projection = nn.Linear(channels, channels, bias=False)
        # Preserve the two historical buffer names for strict compatibility
        # with all existing center-scan checkpoints. Non-center modes add one
        # explicit buffer containing only their additional paths.
        self.register_buffer(
            "primary_spiral_indices", orders[0], persistent=True
        )
        self.register_buffer(
            "transposed_spiral_indices",
            orders[1],
            persistent=True,
        )
        if len(orders) > 2:
            self.register_buffer(
                "additional_scan_indices",
                torch.stack(orders[2:]),
                persistent=True,
            )

    def _scan_indices(self) -> tuple[torch.Tensor, ...]:
        paths = (
            self.primary_spiral_indices,
            self.transposed_spiral_indices,
        )
        additional = getattr(self, "additional_scan_indices", None)
        if additional is None:
            return paths
        return paths + tuple(additional[index] for index in range(additional.shape[0]))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = features.mean(dim=(2, 3)).unsqueeze(1)
        weights = torch.softmax(self.skip_filter(weights).squeeze(1), dim=-1)

        projected = _channel_linear(features, self.input_projection)
        projected = torch.nn.functional.silu(self.depthwise(projected))
        batch, channels, height, width = projected.shape
        tokens = projected.flatten(2).transpose(1, 2)
        paths = self._scan_indices()
        ordered = torch.stack(
            tuple(tokens.index_select(1, path) for path in paths), dim=1
        )
        scanned = self.scan(ordered)
        restored_paths = tuple(
            scanned[:, index].new_empty(scanned[:, index].shape).index_copy(
                1, path, scanned[:, index]
            )
            for index, path in enumerate(paths)
        )
        restored = self.scan.normalization(sum(restored_paths))
        restored = restored.transpose(1, 2).reshape(batch, channels, height, width)
        gated = restored * weights[:, :, None, None]
        return _channel_linear(gated, self.output_projection)


class _SpectralBidirectionalScanModule(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        group_width: int,
        backend: PaperScanBackend,
        d_state: int,
        d_conv: int,
        expand: int,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.group_width = group_width
        self.group_count = channels // group_width
        self.skip_filter = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=True)
        self.input_projection = nn.Linear(channels, channels, bias=False)
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=True,
        )
        self.scan = _BidirectionalSelectiveScan(
            self.group_count,
            backend=backend,
            d_state=d_state,
        )
        self.output_projection = nn.Linear(channels, channels, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = features.mean(dim=(2, 3)).unsqueeze(1)
        weights = torch.softmax(self.skip_filter(weights).squeeze(1), dim=-1)

        projected = _channel_linear(features, self.input_projection)
        projected = torch.nn.functional.silu(self.depthwise(projected))
        batch, channels, height, width = projected.shape
        grouped = projected.permute(0, 2, 3, 1).reshape(
            batch * height * width,
            self.group_count,
            self.group_width,
        ).transpose(1, 2)
        directions = torch.stack(
            (grouped, torch.flip(grouped, dims=(1, 2))), dim=1
        )
        scanned = self.scan(directions)
        merged = scanned[:, 0] + torch.flip(scanned[:, 1], dims=(1, 2))
        merged = self.scan.normalization(merged)
        restored = merged.transpose(1, 2).reshape(
            batch, height, width, channels
        ).permute(0, 3, 1, 2)
        gated = restored * weights[:, :, None, None]
        return _channel_linear(gated, self.output_projection)


class _SpatialSpectralFusion(nn.Module):
    def __init__(self, channels: int, *, reduction: int) -> None:
        super().__init__()
        reduced = channels // reduction
        self.normalization = nn.LayerNorm(channels)
        self.enhance = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(reduced, channels, kernel_size=3, padding=1, bias=True),
        )
        self.output_projection = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, spatial: torch.Tensor, spectral: torch.Tensor) -> torch.Tensor:
        if spatial.shape != spectral.shape:
            raise ValueError("spatial and spectral features must have equal shapes")
        combined = spatial + spectral
        enhanced = self.enhance(_channel_norm(combined, self.normalization))
        probabilities = torch.softmax(enhanced.mean(dim=(2, 3)), dim=-1)
        complementary = probabilities[:, :, None, None] * combined
        return self.output_projection(complementary) + combined


class _MultiScaleSpatialContext(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        normalization: PaperNormalization = "batch",
        branch_mask: tuple[bool, bool, bool] = (True, True, True),
    ) -> None:
        super().__init__()
        if (
            len(branch_mask) != 3
            or any(not isinstance(value, bool) for value in branch_mask)
            or not any(branch_mask)
        ):
            raise ValueError(
                "context_branch_mask must contain three booleans with at least one active"
            )
        self.register_buffer(
            "branch_mask",
            torch.tensor(branch_mask, dtype=torch.bool),
            # Keep strict compatibility with all pre-T14 checkpoints.  The
            # mask is frozen in effective-config/checkpoint metadata instead
            # of changing the historical model state schema.
            persistent=False,
        )
        self.branch_1 = _ConvNormActivation(
            channels, channels, (1, 1), normalization=normalization
        )
        self.branch_3 = nn.Sequential(
            _ConvNormActivation(
                channels, channels, (3, 1), normalization=normalization
            ),
            _ConvNormActivation(
                channels, channels, (1, 3), normalization=normalization
            ),
        )
        self.branch_5 = nn.Sequential(
            _ConvNormActivation(
                channels, channels, (5, 1), normalization=normalization
            ),
            _ConvNormActivation(
                channels, channels, (1, 5), normalization=normalization
            ),
        )
        self.output = _ConvNormActivation(
            channels, channels, (1, 1), normalization=normalization
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        contextual, _ = self.forward_with_scales(features)
        return contextual

    def forward_with_scales(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return the contextual result and aligned 1/3/5 branch evidence."""
        scales = (
            self.branch_1(features),
            self.branch_3(features),
            self.branch_5(features),
        )
        # Every branch remains instantiated and executed.  The immutable buffer
        # only masks its contribution, keeping allocated/trainable parameter
        # counts identical for the S1/S3/S5 controls.
        weighted = tuple(
            scale * self.branch_mask[index].to(dtype=scale.dtype)
            for index, scale in enumerate(scales)
        )
        contextual = self.output(torch.nn.functional.gelu(sum(weighted)))
        # Downstream PSB/MSBA must observe the same frozen control; exposing
        # raw inactive branches here would silently reintroduce them through
        # semantic routing (especially in Toulouse A7).
        return contextual, weighted


class _ConvNormActivation(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: tuple[int, int],
        *,
        normalization: PaperNormalization = "batch",
    ):
        padding = (kernel[0] // 2, kernel[1] // 2)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel,
                padding=padding,
                bias=True,
            ),
            _normalization_2d(out_channels, normalization),
            nn.GELU(),
        )


def _normalization_2d(
    channels: int, mode: PaperNormalization
) -> nn.Module:
    """Build paper BN, few-shot GN, or their channel-partitioned hybrid."""
    if mode == "batch":
        return nn.BatchNorm2d(channels)
    if mode == "group":
        group_count = min(8, channels)
        while channels % group_count != 0:
            group_count -= 1
        return nn.GroupNorm(group_count, channels)
    if mode == "hybrid":
        return _BatchGroupNorm2d(channels)
    raise ValueError(f"Unsupported normalization: {mode}")


class _BatchGroupNorm2d(nn.Module):
    """Preserve BN class detail and GN tile invariance on disjoint channels.

    The partition is fixed rather than validation-conditioned, so screening
    this module cannot leak tile identities or validation statistics.  It is
    an IBN-style normalization adapted to the empirically complementary BN/GN
    behavior observed under the Toulouse spatially disjoint protocol.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 2:
            raise ValueError("hybrid normalization requires at least two channels")
        self.batch_channels = channels // 2
        self.group_channels = channels - self.batch_channels
        group_count = min(8, self.group_channels)
        while self.group_channels % group_count != 0:
            group_count -= 1
        self.batch = nn.BatchNorm2d(self.batch_channels)
        self.group = nn.GroupNorm(group_count, self.group_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError("hybrid normalization expects [N, C, H, W]")
        expected = self.batch_channels + self.group_channels
        if features.shape[1] != expected:
            raise ValueError(
                f"hybrid normalization expected {expected} channels, "
                f"received {features.shape[1]}"
            )
        batch_part, group_part = features.split(
            (self.batch_channels, self.group_channels), dim=1
        )
        return torch.cat((self.batch(batch_part), self.group(group_part)), dim=1)


class _BidirectionalSelectiveScan(nn.Module):
    def __init__(
        self,
        d_model: int,
        *,
        backend: PaperScanBackend,
        d_state: int,
        direction_count: int = 2,
    ) -> None:
        super().__init__()
        if direction_count < 1:
            raise ValueError("direction_count must be positive")
        self.backend = backend
        self.d_model = d_model
        self.d_state = d_state
        self.direction_count = int(direction_count)
        self.normalization = nn.LayerNorm(d_model)
        if backend == "reference":
            self.reference_scans = nn.ModuleList(
                ReferenceSelectiveStateSpaceBlock(d_model)
                for _ in range(self.direction_count)
            )
        else:
            if _selective_scan_fn is None:
                message = "mamba-ssm is required for native_mamba"
                if _MAMBA_IMPORT_ERROR is None:
                    raise RuntimeError(message)
                raise RuntimeError(message) from _MAMBA_IMPORT_ERROR
            self.dt_rank = math.ceil(d_model / 16)
            self.x_projection_weight = nn.Parameter(
                torch.empty(
                    self.direction_count,
                    self.dt_rank + 2 * d_state,
                    d_model,
                )
            )
            self.delta_projection_weight = nn.Parameter(
                torch.empty(self.direction_count, d_model, self.dt_rank)
            )
            self.delta_projection_bias = nn.Parameter(
                torch.empty(self.direction_count, d_model)
            )
            state_indices = torch.arange(1, d_state + 1, dtype=torch.float32)
            state_matrix = state_indices.repeat(self.direction_count * d_model, 1)
            self.a_log = nn.Parameter(torch.log(state_matrix))
            self.skip = nn.Parameter(torch.ones(self.direction_count * d_model))
            self._initialize_native_parameters()

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        if sequences.ndim != 4 or sequences.shape[1] != self.direction_count:
            raise ValueError(
                "sequences must have shape "
                f"[batch, {self.direction_count}, length, d_model]"
            )
        if sequences.shape[-1] != self.d_model:
            raise ValueError("sequence feature dimension does not match d_model")
        if self.backend == "reference":
            return torch.stack(
                tuple(
                    scan(sequences[:, index]).tokens
                    for index, scan in enumerate(self.reference_scans)
                ),
                dim=1,
            )
        batch, _, length, _ = sequences.shape
        xs = sequences.permute(0, 1, 3, 2).contiguous()
        projected = torch.einsum(
            "b k d l, k c d -> b k c l", xs, self.x_projection_weight
        )
        delta_low_rank, b_values, c_values = torch.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        delta = torch.einsum(
            "b k r l, k d r -> b k d l",
            delta_low_rank,
            self.delta_projection_weight,
        )
        transition = -torch.exp(self.a_log.float())
        scanned = _selective_scan_fn(
            xs.reshape(batch, -1, length),
            delta.reshape(batch, -1, length),
            transition,
            b_values.contiguous(),
            c_values.contiguous(),
            self.skip.float(),
            delta_bias=self.delta_projection_bias.reshape(-1).float(),
            delta_softplus=True,
        )
        return scanned.reshape(
            batch, self.direction_count, self.d_model, length
        ).permute(0, 1, 3, 2)

    def _initialize_native_parameters(self) -> None:
        for direction in range(self.direction_count):
            # Match the default initialization of the bias-free Linear layers
            # represented by this stacked parameter.  Keeping the directions
            # stacked avoids duplicate outer projections while preserving the
            # initialization used by a conventional Mamba x_proj.
            nn.init.kaiming_uniform_(
                self.x_projection_weight[direction], a=math.sqrt(5)
            )
        scale = self.dt_rank**-0.5
        nn.init.uniform_(self.delta_projection_weight, -scale, scale)
        initial_delta = torch.exp(
            torch.rand(self.direction_count, self.d_model)
            * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp(min=1.0e-4)
        inverse_softplus = initial_delta + torch.log(-torch.expm1(-initial_delta))
        with torch.no_grad():
            self.delta_projection_bias.copy_(inverse_softplus)


def _channel_linear(features: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    return layer(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _channel_norm(features: torch.Tensor, layer: nn.LayerNorm) -> torch.Tensor:
    return layer(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
