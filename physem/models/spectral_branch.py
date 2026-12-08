"""Real-waveband WAT/AGSS selective-state branch without classification heads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from physem.models.agss import AttributeGroundedSelectiveScan
from physem.models.attribute_support import AttributeWavelengthSupport
from physem.models.native_delta_mamba import NativeDeltaHookMambaBlock
from physem.models.reference_ssm import ReferenceSelectiveStateSpaceBlock
from physem.models.wavelength_tokenizer import WavelengthAwareTokenizer, WavelengthMode


SpectralScanBackend = Literal["reference", "native_delta_hook"]


@dataclass(frozen=True)
class WavelengthSemanticSpectralOutput:
    """Spectral features and all physical intermediates needed by losses."""

    features: torch.Tensor
    tokens: torch.Tensor
    evidence_logits: torch.Tensor
    support: torch.Tensor
    valid_attributes: torch.Tensor
    agss_gate: torch.Tensor
    agss_token_contrast: torch.Tensor
    delta: torch.Tensor
    modulated_delta: torch.Tensor


class WavelengthSemanticSpectralBranch(nn.Module):
    """Apply WAT, support-grounded AGSS, and selective-state modulation.

    AGSS retains the original Delta hook and optionally applies a bounded
    support-contrast modulation to the spectral tokens.  The latter is an
    explicit architectural switch used by causal ablations; its zero value
    preserves checkpoints and behavior from the Delta-only implementation.
    """

    def __init__(
        self,
        *,
        patch_size: int,
        d_model: int,
        max_bands: int,
        num_layers: int = 1,
        use_fwhm: bool = False,
        use_band_position: bool = True,
        metadata_residual_scale: float = 0.0,
        support_smoothing_nm: float = 10.0,
        agss_gamma: float = 1.0,
        agss_eta: float = 0.2,
        agss_feature_scale: float = 0.0,
        agss_gate_mode: Literal["simplex", "mean_one"] = "simplex",
        agss_gate_max: float = 4.0,
        agss_projection_init: Literal["zero", "identity"] = "zero",
        dropout: float = 0.0,
        scan_backend: SpectralScanBackend = "reference",
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if scan_backend not in {"reference", "native_delta_hook"}:
            raise ValueError(f"Unsupported spectral scan backend: {scan_backend}")
        self.d_model = int(d_model)
        self.agss_eta = float(agss_eta)
        if not 0.0 <= agss_feature_scale <= 1.0:
            raise ValueError("agss_feature_scale must lie in [0, 1]")
        self.agss_feature_scale = float(agss_feature_scale)
        if self.agss_feature_scale > 0.0:
            # Keep the new path opt-in so checkpoints created by the former
            # Delta-only branch remain loadable without synthetic state keys.
            self.agss_feature_projection: nn.Linear | None = nn.Linear(
                d_model, d_model, bias=False
            )
            # ``identity`` is used by the exploratory stronger-gating recipe:
            # it exposes the audited support contrast from the first update
            # while remaining deterministic.  ``zero`` preserves the former
            # no-op initialization for backwards-compatible checkpoints.
            if agss_projection_init == "zero":
                nn.init.zeros_(self.agss_feature_projection.weight)
            elif agss_projection_init == "identity":
                nn.init.eye_(self.agss_feature_projection.weight)
            else:
                raise ValueError("agss_projection_init must be zero or identity")
        else:
            self.agss_feature_projection = None
        self.scan_backend = scan_backend
        self.tokenizer = WavelengthAwareTokenizer(
            patch_size,
            d_model,
            max_bands,
            use_fwhm=use_fwhm,
            use_band_position=use_band_position,
            metadata_residual_scale=metadata_residual_scale,
            dropout=dropout,
        )
        self.support_builder = AttributeWavelengthSupport(support_smoothing_nm)
        self.agss = AttributeGroundedSelectiveScan(
            d_model,
            gamma=agss_gamma,
            eta=agss_eta,
            gate_mode=agss_gate_mode,
            gate_max=agss_gate_max,
        )
        self.scan_blocks = nn.ModuleList(
            _make_spectral_scan_block(
                scan_backend,
                d_model=d_model,
                dropout=dropout,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
            )
            for _ in range(num_layers)
        )
        self.final_normalization = nn.LayerNorm(d_model)
        self.evidence_head = nn.Linear(d_model, 1)

    def forward(
        self,
        patches: torch.Tensor,
        *,
        wavelength_mode: WavelengthMode,
        wavelengths_nm: torch.Tensor | None = None,
        fwhm_nm: torch.Tensor | None = None,
        wavelength_permutation: torch.Tensor | None = None,
        attribute_tokens: torch.Tensor | None = None,
        attribute_ranges_nm: torch.Tensor | None = None,
        attribute_mask: torch.Tensor | None = None,
        attribute_weights: torch.Tensor | None = None,
        apply_agss: bool = True,
        support_wavelengths_nm: torch.Tensor | None = None,
    ) -> WavelengthSemanticSpectralOutput:
        """Run the physical spectral branch with no metadata fallback."""
        tokenized = self.tokenizer(
            patches,
            mode=wavelength_mode,
            wavelengths_nm=wavelengths_nm,
            fwhm_nm=fwhm_nm,
            wavelength_permutation=wavelength_permutation,
        )
        tokens = tokenized.tokens
        batch_size, bands, _ = tokens.shape
        if attribute_tokens is None and attribute_ranges_nm is None:
            if attribute_mask is not None or attribute_weights is not None:
                raise ValueError("Attribute mask/weights require attribute tokens")
            support = tokens.new_zeros((batch_size, 0, bands))
            valid_attributes = torch.zeros(
                (batch_size, 0), device=tokens.device, dtype=torch.bool
            )
            agss_gate = tokens.new_zeros((batch_size, bands))
        elif attribute_tokens is None or attribute_ranges_nm is None:
            raise ValueError(
                "attribute_tokens and attribute_ranges_nm must be provided together"
            )
        else:
            effective_support_wavelengths = (
                tokenized.effective_wavelengths_nm
                if support_wavelengths_nm is None
                else support_wavelengths_nm
            )
            if effective_support_wavelengths is None:
                raise ValueError("Physical attributes require support wavelengths")
            if effective_support_wavelengths.ndim == 1:
                effective_support_wavelengths = effective_support_wavelengths.unsqueeze(
                    0
                ).expand(batch_size, -1)
            support_output = self.support_builder(
                effective_support_wavelengths,
                attribute_ranges_nm,
                attribute_mask=attribute_mask,
            )
            support = support_output.support
            valid_attributes = support_output.valid_attributes
            if apply_agss:
                agss_output = self.agss(
                    tokens,
                    attribute_tokens,
                    support,
                    valid_attributes,
                    attribute_weights=attribute_weights,
                )
                agss_gate = agss_output.gate
            else:
                if attribute_weights is not None:
                    raise ValueError("attribute_weights require apply_agss=True")
                agss_gate = tokens.new_zeros((batch_size, bands))

        # The original AGSS path only changed Delta.  With simplex gates this
        # makes the average modulation O(1 / bands), which is nearly invisible
        # for hyperspectral inputs.  The bounded contrast path below exposes
        # the *shape* of the attribute support to the spectral representation
        # while retaining an exact identity when AGSS is disabled.  Normalizing
        # by the per-sample mean makes the operation invariant to whether the
        # gate is simplex- or mean-one-normalized; tanh bounds the residual for
        # stable training and reproducible controls.
        agss_token_contrast = tokens.new_zeros((batch_size, bands))
        if apply_agss and self.agss_feature_scale > 0.0:
            gate_mean = agss_gate.mean(dim=-1, keepdim=True)
            has_gate = gate_mean > self.agss.epsilon
            relative_gate = agss_gate / gate_mean.clamp_min(self.agss.epsilon)
            agss_token_contrast = torch.where(
                has_gate,
                torch.tanh(relative_gate - 1.0),
                torch.zeros_like(relative_gate),
            )
            if self.agss_feature_projection is None:
                raise RuntimeError("AGSS feature projection is missing")

        last_delta: torch.Tensor | None = None
        last_modulated_delta: torch.Tensor | None = None
        for block in self.scan_blocks:
            # The native CUDA hook validates its gate in [0, 1].  The
            # ``mean_one`` AGSS mode keeps an interpretable, unclipped gate
            # for diagnostics and can exceed one, so only the kernel input is
            # bounded here; the raw gate remains part of the returned output.
            scan_gate = agss_gate.clamp(0.0, 1.0)
            scan_output = block(
                tokens, agss_gate=scan_gate, agss_eta=self.agss_eta
            )
            tokens = scan_output.tokens
            last_delta = scan_output.delta
            last_modulated_delta = scan_output.modulated_delta
        if last_delta is None or last_modulated_delta is None:
            raise RuntimeError("At least one spectral scan block is required")
        normalized = self.final_normalization(tokens)
        if apply_agss and self.agss_feature_scale > 0.0:
            if self.agss_feature_projection is None:
                raise RuntimeError("AGSS feature projection is missing")
            # Apply the learned residual after the scan normalization so its
            # support-dependent direction cannot be removed by the block's
            # per-token LayerNorm.  No-AGSS remains an exact identity.
            normalized = normalized + self.agss_feature_scale * (
                agss_token_contrast.unsqueeze(-1)
                * self.agss_feature_projection(normalized)
            )
        return WavelengthSemanticSpectralOutput(
            features=normalized.mean(dim=1),
            tokens=tokens,
            evidence_logits=self.evidence_head(normalized).squeeze(-1),
            support=support,
            valid_attributes=valid_attributes,
            agss_gate=agss_gate,
            agss_token_contrast=agss_token_contrast,
            delta=last_delta,
            modulated_delta=last_modulated_delta,
        )


def _make_spectral_scan_block(
    backend: SpectralScanBackend,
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
