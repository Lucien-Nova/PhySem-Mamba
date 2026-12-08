"""Integrated M-A PhySem model with spatial and real-wavelength branches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from physem.knowledge.tensors import StructuredKnowledgeTensors
from physem.models.center_scan_visual import (
    CenterScanVisualOutput,
    CleanRoomCenterScanVisualBackbone,
    DualExpertVisualOutput,
    PaperCenterMambaDSFormerHybridVisualBackbone,
    PaperCenterMambaVisualBackbone,
    SpatialScanBackend,
)
from physem.models.knowledge_encoder import (
    StructuredKnowledgeEncoder,
    StructuredKnowledgeEncoding,
    class_mixture_attribute_weights,
)
from physem.models.psb_msba import (
    ClassPairCurriculum,
    PairMode,
    PairwiseSemanticMSBARouter,
    PSBMSBAOutput,
)
from physem.models.spectral_branch import (
    SpectralScanBackend,
    WavelengthSemanticSpectralBranch,
    WavelengthSemanticSpectralOutput,
)
from physem.models.wavelength_tokenizer import WavelengthMode


@dataclass(frozen=True)
class ParallelPhySemOutput:
    """Predictions and auditable outputs from every integrated branch."""

    logits: torch.Tensor
    visual_logits: torch.Tensor
    semantic_logits: torch.Tensor | None
    class_evidence_logits: torch.Tensor | None
    physical_group_logits: torch.Tensor | None
    preliminary_logits: torch.Tensor
    fused_features: torch.Tensor
    visual: CenterScanVisualOutput
    spectral: WavelengthSemanticSpectralOutput
    knowledge: StructuredKnowledgeEncoding | None
    psb_msba: PSBMSBAOutput | None
    semantic_gate: torch.Tensor | None
    physical_group_gate: torch.Tensor | None


class ParallelPhySemCenterMamba(nn.Module):
    """M-A model: clean-room center scan plus real-band WAT/AGSS branch.

    Attribute selection uses preliminary predicted class probabilities. Targets
    may enter only the explicitly configured PSB curriculum during training;
    they never select attributes or enter inference.
    """

    def __init__(
        self,
        *,
        in_bands: int,
        patch_size: int,
        d_model: int,
        text_dim: int,
        num_classes: int,
        max_bands: int,
        scale_kernels: tuple[int, ...] = (1, 3, 5),
        visual_backbone: Literal[
            "legacy_center_scan",
            "paper_centermamba",
            "paper_centermamba_dsformer_hybrid",
        ] = "legacy_center_scan",
        visual_scan_backend: SpatialScanBackend = "reference",
        spectral_scan_backend: SpectralScanBackend = "reference",
        visual_scan_layers: int = 1,
        spectral_scan_layers: int = 1,
        psb_hidden_dim: int = 128,
        pair_mode: PairMode = "curriculum",
        curriculum: ClassPairCurriculum | None = None,
        support_smoothing_nm: float = 10.0,
        use_band_position: bool = True,
        metadata_residual_scale: float = 0.0,
        agss_gamma: float = 1.0,
        agss_eta: float = 0.2,
        agss_feature_scale: float = 0.0,
        agss_gate_mode: Literal["simplex", "mean_one"] = "simplex",
        agss_gate_max: float = 4.0,
        agss_projection_init: Literal["zero", "identity"] = "zero",
        semantic_temperature: float = 0.07,
        fusion_alpha: float = 0.5,
        preliminary_residual: bool = False,
        enable_agss: bool = True,
        enable_semantic_fusion: bool = True,
        enable_semantic_boundary_router: bool = True,
        enable_class_evidence_fusion: bool = False,
        physical_group_count: int = 0,
        enable_adaptive_semantic_gate: bool = False,
        enable_adaptive_boundary_gate: bool = False,
        enable_group_conditioned_fusion: bool = False,
        adaptive_gate_hidden_dim: int = 64,
        adaptive_semantic_gate_init: float = 0.1,
        adaptive_boundary_gate_init: float = 0.1,
        enable_semantic_agreement_gate: bool = False,
        semantic_agreement_temperature: float = 0.25,
        semantic_probability_blend: bool = False,
        enable_semantic_classwise_gate: bool = False,
        semantic_fusion_mode: Literal[
            "fixed",
            "zero_init_residual",
            "normalized_fixed",
            "normalized_detached",
        ] = "fixed",
        boundary_router_fusion_mode: Literal["replace", "zero_init_residual"] = "replace",
        explicit_boundary_head: bool = False,
        detach_attribute_selector: bool = False,
        dropout: float = 0.0,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        paper_spectral_group_width: int = 8,
        paper_fusion_reduction: int = 2,
        paper_spatial_scan_mode: Literal[
            "center", "cross", "omnidirectional"
        ] = "center",
        paper_normalization: Literal["batch", "group", "hybrid"] = "batch",
        paper_stem_normalization: Literal["batch", "group", "hybrid"] | None = None,
        paper_context_normalization: Literal["batch", "group", "hybrid"] | None = None,
        visual_context_branch_mask: tuple[bool, bool, bool] = (True, True, True),
        robust_embed_dim: int = 128,
        robust_depth: int = 6,
        robust_heads: int = 8,
        robust_kernel_size: int = 3,
        robust_keep_ratio: float = 0.4,
        robust_group_num: int = 4,
        visual_projection_mean: torch.Tensor | None = None,
        visual_projection_components: torch.Tensor | None = None,
        empirical_anchor_spectra: torch.Tensor | None = None,
        enable_empirical_anchor_fusion: bool = False,
    ) -> None:
        super().__init__()
        if semantic_temperature <= 0:
            raise ValueError("semantic_temperature must be strictly positive")
        if not 0 <= fusion_alpha <= 1:
            raise ValueError("fusion_alpha must lie in [0, 1]")
        if pair_mode == "curriculum" and curriculum is None:
            raise ValueError("curriculum pair mode requires a schedule")
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.semantic_temperature = float(semantic_temperature)
        self.fusion_alpha = float(fusion_alpha)
        self.preliminary_residual = bool(preliminary_residual)
        self.enable_agss = bool(enable_agss)
        self.enable_semantic_fusion = bool(enable_semantic_fusion)
        self.enable_semantic_boundary_router = bool(
            enable_semantic_boundary_router
        )
        self.enable_class_evidence_fusion = bool(enable_class_evidence_fusion)
        self.enable_adaptive_semantic_gate = bool(enable_adaptive_semantic_gate)
        self.enable_adaptive_boundary_gate = bool(enable_adaptive_boundary_gate)
        self.enable_group_conditioned_fusion = bool(enable_group_conditioned_fusion)
        self.enable_semantic_agreement_gate = bool(enable_semantic_agreement_gate)
        self.semantic_probability_blend = bool(semantic_probability_blend)
        self.enable_semantic_classwise_gate = bool(enable_semantic_classwise_gate)
        if semantic_agreement_temperature <= 0:
            raise ValueError("semantic_agreement_temperature must be positive")
        self.semantic_agreement_temperature = float(semantic_agreement_temperature)
        if adaptive_gate_hidden_dim < 1:
            raise ValueError("adaptive_gate_hidden_dim must be positive")
        self.adaptive_gate_hidden_dim = int(adaptive_gate_hidden_dim)
        for name, value in (
            ("adaptive_semantic_gate_init", adaptive_semantic_gate_init),
            ("adaptive_boundary_gate_init", adaptive_boundary_gate_init),
        ):
            if not 0.0 < float(value) < 1.0:
                raise ValueError(f"{name} must lie strictly between 0 and 1")
        self.adaptive_semantic_gate_init = float(adaptive_semantic_gate_init)
        self.adaptive_boundary_gate_init = float(adaptive_boundary_gate_init)
        if physical_group_count < 0:
            raise ValueError("physical_group_count must be non-negative")
        self.physical_group_count = int(physical_group_count)
        if self.enable_group_conditioned_fusion and self.physical_group_count < 1:
            raise ValueError(
                "Group-conditioned fusion requires physical_group_count > 0"
            )
        if semantic_fusion_mode not in {
            "fixed",
            "zero_init_residual",
            "normalized_fixed",
            "normalized_detached",
        }:
            raise ValueError("Unsupported semantic_fusion_mode")
        if boundary_router_fusion_mode not in {"replace", "zero_init_residual"}:
            raise ValueError("Unsupported boundary_router_fusion_mode")
        self.semantic_fusion_mode = semantic_fusion_mode
        self.boundary_router_fusion_mode = boundary_router_fusion_mode
        if explicit_boundary_head and not self.enable_semantic_boundary_router:
            raise ValueError(
                "explicit_boundary_head requires semantic boundary routing"
            )
        self.detach_attribute_selector = bool(detach_attribute_selector)
        self.in_bands = int(in_bands)
        self.enable_empirical_anchor_fusion = bool(enable_empirical_anchor_fusion)
        if empirical_anchor_spectra is not None:
            if empirical_anchor_spectra.shape != (num_classes, in_bands):
                raise ValueError(
                    "empirical_anchor_spectra must have shape [classes, bands]"
                )
            if not torch.is_floating_point(empirical_anchor_spectra):
                raise TypeError("empirical_anchor_spectra must be floating point")
            self.register_buffer(
                "empirical_anchor_spectra",
                empirical_anchor_spectra.detach().clone(),
            )
            self.empirical_anchor_projection = nn.Linear(in_bands, d_model, bias=False)
            self.empirical_anchor_residual_scale = nn.Parameter(torch.zeros(()))
        else:
            self.register_buffer("empirical_anchor_spectra", None)
            self.empirical_anchor_projection = None
            self.register_parameter("empirical_anchor_residual_scale", None)
        if self.enable_empirical_anchor_fusion and empirical_anchor_spectra is None:
            raise ValueError(
                "Empirical anchor fusion requires empirical_anchor_spectra"
            )
        if (visual_projection_mean is None) != (
            visual_projection_components is None
        ):
            raise ValueError(
                "visual projection mean and components must be provided together"
            )
        visual_in_bands = self.in_bands
        if visual_projection_mean is None:
            # ``None`` buffers are excluded from state_dict, preserving strict
            # compatibility with checkpoints created before this mechanism.
            self.register_buffer("visual_projection_mean", None)
            self.register_buffer("visual_projection_components", None)
        else:
            mean = torch.as_tensor(visual_projection_mean, dtype=torch.float32)
            components = torch.as_tensor(
                visual_projection_components, dtype=torch.float32
            )
            if mean.shape != (self.in_bands,):
                raise ValueError(
                    "visual projection mean must have shape [input bands]"
                )
            if (
                components.ndim != 2
                or components.shape[1] != self.in_bands
                or components.shape[0] < 1
            ):
                raise ValueError(
                    "visual projection components must have shape "
                    "[components, input bands]"
                )
            if not torch.isfinite(mean).all() or not torch.isfinite(components).all():
                raise ValueError("visual projection contains NaN/Inf")
            self.register_buffer(
                "visual_projection_mean", mean.detach().clone(), persistent=True
            )
            self.register_buffer(
                "visual_projection_components",
                components.detach().clone(),
                persistent=True,
            )
            visual_in_bands = int(components.shape[0])
        self.visual_in_bands = visual_in_bands
        if visual_backbone == "legacy_center_scan":
            self.visual_branch = CleanRoomCenterScanVisualBackbone(
                in_bands=visual_in_bands,
                patch_size=patch_size,
                d_model=d_model,
                num_classes=num_classes,
                scale_kernels=scale_kernels,
                num_scan_layers=visual_scan_layers,
                scan_backend=visual_scan_backend,
                dropout=dropout,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
            )
        elif visual_backbone == "paper_centermamba":
            if tuple(scale_kernels) != (1, 3, 5):
                raise ValueError(
                    "paper_centermamba exposes the fixed MSCM scales (1, 3, 5)"
                )
            self.visual_branch = PaperCenterMambaVisualBackbone(
                in_bands=visual_in_bands,
                patch_size=patch_size,
                d_model=d_model,
                num_classes=num_classes,
                scan_backend=visual_scan_backend,
                spectral_group_width=paper_spectral_group_width,
                fusion_reduction=paper_fusion_reduction,
                spatial_scan_mode=paper_spatial_scan_mode,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                normalization=paper_normalization,
                stem_normalization=paper_stem_normalization,
                context_normalization=paper_context_normalization,
                context_branch_mask=visual_context_branch_mask,
            )
        elif visual_backbone == "paper_centermamba_dsformer_hybrid":
            if tuple(scale_kernels) != (1, 3, 5):
                raise ValueError(
                    "paper_centermamba_dsformer_hybrid exposes fixed MSCM scales"
                )
            self.visual_branch = PaperCenterMambaDSFormerHybridVisualBackbone(
                in_bands=visual_in_bands,
                patch_size=patch_size,
                d_model=d_model,
                num_classes=num_classes,
                scan_backend=visual_scan_backend,
                spectral_group_width=paper_spectral_group_width,
                fusion_reduction=paper_fusion_reduction,
                spatial_scan_mode=paper_spatial_scan_mode,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                normalization=paper_normalization,
                stem_normalization=paper_stem_normalization,
                context_normalization=paper_context_normalization,
                context_branch_mask=visual_context_branch_mask,
                robust_embed_dim=robust_embed_dim,
                robust_depth=robust_depth,
                robust_heads=robust_heads,
                robust_kernel_size=robust_kernel_size,
                robust_keep_ratio=robust_keep_ratio,
                robust_group_num=robust_group_num,
            )
        else:
            raise ValueError(f"Unsupported visual_backbone: {visual_backbone}")
        self.spectral_branch = WavelengthSemanticSpectralBranch(
            patch_size=patch_size,
            d_model=d_model,
            max_bands=max_bands,
            num_layers=spectral_scan_layers,
            use_band_position=use_band_position,
            metadata_residual_scale=metadata_residual_scale,
            support_smoothing_nm=support_smoothing_nm,
            agss_gamma=agss_gamma,
            agss_eta=agss_eta,
            agss_feature_scale=agss_feature_scale,
            agss_gate_mode=agss_gate_mode,
            agss_gate_max=agss_gate_max,
            agss_projection_init=agss_projection_init,
            dropout=dropout,
            scan_backend=spectral_scan_backend,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
        )
        self.knowledge_encoder = StructuredKnowledgeEncoder(
            text_dim=text_dim,
            d_model=d_model,
            support_smoothing_nm=support_smoothing_nm,
        )
        self.psb_router = PairwiseSemanticMSBARouter(
            feature_dim=d_model,
            semantic_dim=d_model,
            waveband_pattern_dim=in_bands,
            num_scales=len(scale_kernels),
            hidden_dim=psb_hidden_dim,
            pair_mode=pair_mode,
            curriculum=curriculum,
            explicit_boundary_head=explicit_boundary_head,
        )
        self.branch_fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model, bias=False),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.visual_head = nn.Linear(d_model, num_classes)
        if self.preliminary_residual:
            nn.init.zeros_(self.visual_head.weight)
            nn.init.zeros_(self.visual_head.bias)
        self.prototype_projection = nn.Linear(d_model, d_model, bias=False)
        if self.semantic_fusion_mode == "zero_init_residual":
            if self.enable_adaptive_semantic_gate:
                self.register_parameter("semantic_residual_scale", None)
            else:
                self.semantic_residual_scale = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("semantic_residual_scale", None)
        if self.enable_adaptive_semantic_gate:
            self.semantic_gate_network = nn.Sequential(
                nn.LayerNorm(d_model + num_classes),
                nn.Linear(d_model + num_classes, self.adaptive_gate_hidden_dim),
                nn.GELU(),
                nn.Linear(self.adaptive_gate_hidden_dim, 1),
            )
            _initialize_adaptive_gate(
                self.semantic_gate_network[-1],
                initial_probability=self.adaptive_semantic_gate_init,
            )
        else:
            self.semantic_gate_network = None
        if self.enable_semantic_classwise_gate:
            self.semantic_class_scale = nn.Parameter(
                torch.full((num_classes,), -2.1972246)
            )
        else:
            self.register_parameter("semantic_class_scale", None)
        if self.boundary_router_fusion_mode == "zero_init_residual":
            if self.enable_adaptive_boundary_gate:
                self.register_parameter("boundary_router_residual_scale", None)
            else:
                self.boundary_router_residual_scale = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("boundary_router_residual_scale", None)
        if self.enable_adaptive_boundary_gate:
            self.boundary_gate_network = nn.Sequential(
                nn.LayerNorm(2 * d_model),
                nn.Linear(2 * d_model, self.adaptive_gate_hidden_dim),
                nn.GELU(),
                nn.Linear(self.adaptive_gate_hidden_dim, 1),
            )
            _initialize_adaptive_gate(
                self.boundary_gate_network[-1],
                initial_probability=self.adaptive_boundary_gate_init,
            )
        else:
            self.boundary_gate_network = None
        if self.enable_class_evidence_fusion:
            self.class_evidence_residual_scale = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("class_evidence_residual_scale", None)
        if self.physical_group_count > 0:
            self.physical_group_head = nn.Linear(d_model, self.physical_group_count)
            self.physical_group_residual_scale = nn.Parameter(torch.zeros(()))
            if self.enable_group_conditioned_fusion:
                self.group_gate_network = nn.Sequential(
                    nn.LayerNorm(2 * d_model),
                    nn.Linear(2 * d_model, self.adaptive_gate_hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.adaptive_gate_hidden_dim, 1),
                )
                _initialize_adaptive_gate(self.group_gate_network[-1])
            else:
                self.group_gate_network = None
        else:
            self.physical_group_head = None
            self.register_parameter("physical_group_residual_scale", None)
            self.group_gate_network = None

    def visual_forward(self, patches: torch.Tensor) -> CenterScanVisualOutput:
        """Encode a denoised visual view while preserving raw physical bands."""
        return self.visual_branch(self._project_visual_input(patches))

    def visual_expert_forward(self, patches: torch.Tensor) -> DualExpertVisualOutput:
        """Return both unfused experts of the registered hybrid backbone."""
        projected = self._project_visual_input(patches)
        if not isinstance(
            self.visual_branch,
            PaperCenterMambaDSFormerHybridVisualBackbone,
        ):
            raise RuntimeError("visual expert outputs require the hybrid backbone")
        return self.visual_branch.forward_experts(projected)

    def _project_visual_input(self, patches: torch.Tensor) -> torch.Tensor:
        """Apply the frozen train-center projection exactly once."""
        if patches.ndim != 4 or patches.shape[1] != self.in_bands:
            raise ValueError(
                f"patches must have shape [batch, {self.in_bands}, height, width]"
            )
        projected = patches
        if self.visual_projection_components is not None:
            if self.visual_projection_mean is None:
                raise RuntimeError("visual projection mean is missing")
            centered = patches - self.visual_projection_mean.to(
                dtype=patches.dtype
            ).view(1, -1, 1, 1)
            projected = torch.einsum(
                "ob,nbhw->nohw",
                self.visual_projection_components.to(dtype=patches.dtype),
                centered,
            )
        return projected

    def forward(
        self,
        patches: torch.Tensor,
        *,
        wavelength_mode: WavelengthMode,
        wavelengths_nm: torch.Tensor | None = None,
        fwhm_nm: torch.Tensor | None = None,
        wavelength_permutation: torch.Tensor | None = None,
        support_wavelengths_nm: torch.Tensor | None = None,
        knowledge: StructuredKnowledgeTensors | None = None,
        attribute_text_embeddings: torch.Tensor | None = None,
        class_text_embeddings: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        epoch: int | None = None,
        semantic_stage: Literal["alignment", "full"] = "full",
        class_physical_group_ids: torch.Tensor | None = None,
    ) -> ParallelPhySemOutput:
        """Run baseline degradation or complete knowledge-conditioned routing."""
        if semantic_stage not in {"alignment", "full"}:
            raise ValueError("semantic_stage must be alignment or full")
        visual = self.visual_forward(patches)
        knowledge_encoding: StructuredKnowledgeEncoding | None = None
        effective_class_prototypes: torch.Tensor | None = None
        psb_output: PSBMSBAOutput | None = None
        attribute_tokens = None
        attribute_ranges = None
        attribute_mask = None
        attribute_weights = None
        if knowledge is not None:
            if support_wavelengths_nm is None:
                if wavelength_mode == "exact" and wavelengths_nm is not None:
                    support_wavelengths_nm = wavelengths_nm
                else:
                    raise ValueError(
                        "Structured physical knowledge requires explicit support wavelengths"
                    )
            if attribute_text_embeddings is None or class_text_embeddings is None:
                raise ValueError("Structured knowledge requires frozen text embeddings")
            knowledge_encoding = self.knowledge_encoder(
                knowledge,
                attribute_text_embeddings=attribute_text_embeddings,
                class_text_embeddings=class_text_embeddings,
                wavelengths_nm=support_wavelengths_nm,
            )
            if knowledge_encoding.class_prototypes.shape[0] != self.num_classes:
                raise ValueError("Knowledge class count does not match the model")
            effective_class_prototypes = knowledge_encoding.class_prototypes
            if self.enable_empirical_anchor_fusion:
                if (
                    self.empirical_anchor_spectra is None
                    or self.empirical_anchor_projection is None
                    or self.empirical_anchor_residual_scale is None
                ):
                    raise RuntimeError("Empirical anchor modules are incomplete")
                anchor = self.empirical_anchor_spectra.to(
                    device=effective_class_prototypes.device,
                    dtype=effective_class_prototypes.dtype,
                )
                anchor_features = F.normalize(
                    self.empirical_anchor_projection(anchor), dim=-1
                )
                effective_class_prototypes = F.normalize(
                    effective_class_prototypes
                    + torch.tanh(self.empirical_anchor_residual_scale)
                    * anchor_features,
                    dim=-1,
                )
            attribute_tokens = knowledge_encoding.attribute_tokens
            attribute_ranges = knowledge_encoding.attribute_ranges_nm
            attribute_mask = knowledge_encoding.valid_attributes
            if self.enable_agss:
                probabilities = torch.softmax(visual.preliminary_logits, dim=-1)
                attribute_weights = class_mixture_attribute_weights(
                    probabilities,
                    knowledge_encoding,
                    detach_probabilities=self.detach_attribute_selector,
                )

        spectral = self.spectral_branch(
            patches,
            wavelength_mode=wavelength_mode,
            wavelengths_nm=wavelengths_nm,
            fwhm_nm=fwhm_nm,
            wavelength_permutation=wavelength_permutation,
            attribute_tokens=attribute_tokens,
            attribute_ranges_nm=attribute_ranges,
            attribute_mask=attribute_mask,
            attribute_weights=attribute_weights,
            apply_agss=self.enable_agss,
            support_wavelengths_nm=support_wavelengths_nm,
        )
        visual_features = visual.pooled_features
        if (
            knowledge_encoding is not None
            and semantic_stage == "full"
            and self.enable_semantic_boundary_router
        ):
            psb_output = self.psb_router(
                visual.multi_scale_features,
                class_embeddings=effective_class_prototypes,
                class_waveband_patterns=knowledge_encoding.class_waveband_patterns,
                logits=visual.preliminary_logits,
                targets=targets,
                epoch=epoch,
                confusable_mask=knowledge_encoding.confusable_mask,
            )
            routed_features = psb_output.fused_features.mean(dim=(2, 3))
            if self.enable_adaptive_boundary_gate:
                if self.boundary_gate_network is None:
                    raise RuntimeError("Missing adaptive boundary gate network")
                boundary_input = torch.cat(
                    (
                        F.normalize(visual_features, dim=-1),
                        F.normalize(routed_features, dim=-1),
                    ),
                    dim=-1,
                )
                boundary_gate = torch.sigmoid(
                    self.boundary_gate_network(boundary_input)
                ).squeeze(-1)
                visual_features = visual_features + boundary_gate.unsqueeze(-1) * (
                    routed_features - visual_features
                )
            elif self.boundary_router_fusion_mode == "zero_init_residual":
                if self.boundary_router_residual_scale is None:
                    raise RuntimeError("Missing boundary router residual scale")
                ratio = torch.tanh(self.boundary_router_residual_scale)
                visual_features = visual_features + ratio * (
                    routed_features - visual_features
                )
            else:
                visual_features = routed_features
        fused = self.branch_fusion(
            torch.cat((visual_features, spectral.features), dim=-1)
        )
        visual_logits = self.visual_head(fused)
        if self.preliminary_residual:
            visual_logits = visual.preliminary_logits + visual_logits
        semantic_logits: torch.Tensor | None = None
        class_evidence_logits: torch.Tensor | None = None
        physical_group_logits: torch.Tensor | None = None
        semantic_gate: torch.Tensor | None = None
        physical_group_gate: torch.Tensor | None = None
        logits = visual_logits
        if knowledge_encoding is not None:
            projected = F.normalize(self.prototype_projection(fused), dim=-1)
            prototypes = F.normalize(effective_class_prototypes, dim=-1)
            semantic_logits = projected @ prototypes.transpose(0, 1)
            semantic_logits = semantic_logits / self.semantic_temperature
            if self.enable_semantic_fusion:
                if self.enable_adaptive_semantic_gate:
                    if self.semantic_gate_network is None:
                        raise RuntimeError("Missing adaptive semantic gate network")
                    semantic_input = torch.cat(
                        (
                            F.normalize(fused, dim=-1),
                            F.layer_norm(
                                semantic_logits,
                                (semantic_logits.shape[-1],),
                            ),
                        ),
                        dim=-1,
                    )
                    semantic_gate = torch.sigmoid(
                        self.semantic_gate_network(semantic_input)
                    ).squeeze(-1)
                    centered_semantic = semantic_logits - semantic_logits.mean(
                        dim=-1, keepdim=True
                    )
                    if self.enable_semantic_classwise_gate:
                        class_gate = torch.sigmoid(self.semantic_class_scale)
                        centered_semantic = centered_semantic * class_gate.unsqueeze(0)
                        calibrated_semantic = semantic_logits * class_gate.unsqueeze(0)
                    else:
                        calibrated_semantic = semantic_logits
                    if self.enable_semantic_agreement_gate:
                        # Semantic prototypes are useful only when their
                        # ranking agrees with the visual evidence.  This
                        # differentiable reliability factor suppresses
                        # destructive residuals on confused pixels while
                        # retaining a positive path for agreeing samples.
                        visual_centered = visual_logits - visual_logits.mean(
                            dim=-1, keepdim=True
                        )
                        agreement = (
                            F.normalize(visual_centered, dim=-1)
                            * F.normalize(centered_semantic, dim=-1)
                        ).sum(dim=-1)
                        agreement_gate = torch.sigmoid(
                            agreement / self.semantic_agreement_temperature
                        )
                        semantic_gate = semantic_gate * agreement_gate
                    if self.semantic_probability_blend:
                        # Blend normalized class distributions instead of
                        # adding uncalibrated prototype logits.  This keeps
                        # the visual classifier as the anchor and lets the
                        # semantic branch contribute only a bounded correction.
                        visual_probability = torch.softmax(visual_logits, dim=-1)
                        semantic_probability = torch.softmax(calibrated_semantic, dim=-1)
                        blend = semantic_gate.unsqueeze(-1)
                        logits = torch.log(
                            (1.0 - blend) * visual_probability
                            + blend * semantic_probability
                            + torch.finfo(visual_probability.dtype).tiny
                        )
                    else:
                        logits = visual_logits + semantic_gate.unsqueeze(-1) * centered_semantic
                elif self.semantic_fusion_mode == "zero_init_residual":
                    if self.semantic_residual_scale is None:
                        raise RuntimeError("Missing semantic residual scale")
                    logits = visual_logits + torch.tanh(
                        self.semantic_residual_scale
                    ) * semantic_logits
                elif self.semantic_fusion_mode in {
                    "normalized_fixed",
                    "normalized_detached",
                }:
                    # The contrastive prototype temperature can make semantic
                    # logits substantially larger than the visual logits.  A
                    # fixed convex weight would therefore have a different
                    # effective meaning across seeds and splits.  Match the
                    # per-sample centred scale before blending while retaining
                    # the visual logit mean as the classifier's calibration
                    # anchor.
                    calibration_visual = (
                        visual_logits.detach()
                        if self.semantic_fusion_mode == "normalized_detached"
                        else visual_logits
                    )
                    visual_mean = calibration_visual.mean(dim=-1, keepdim=True)
                    semantic_for_fusion = (
                        semantic_logits.detach()
                        if self.semantic_fusion_mode == "normalized_detached"
                        else semantic_logits
                    )
                    semantic_mean = semantic_for_fusion.mean(dim=-1, keepdim=True)
                    visual_centered = calibration_visual - visual_mean
                    semantic_centered = semantic_for_fusion - semantic_mean
                    visual_scale = visual_centered.std(
                        dim=-1, keepdim=True, unbiased=False
                    ).clamp_min(torch.finfo(visual_logits.dtype).eps)
                    semantic_scale = semantic_centered.std(
                        dim=-1, keepdim=True, unbiased=False
                    ).clamp_min(torch.finfo(semantic_for_fusion.dtype).eps)
                    calibrated_semantic = visual_mean + semantic_centered * (
                        visual_scale / semantic_scale
                    )
                    if self.semantic_fusion_mode == "normalized_detached":
                        # Keep the visual classifier's gradient path identical
                        # to the no-fusion control.  The semantic branch is a
                        # forward-only correction; otherwise the convex blend
                        # would scale visual gradients by ``fusion_alpha`` and
                        # silently change the training problem.
                        residual = (
                            calibrated_semantic - visual_logits
                        ).detach()
                        logits = visual_logits + (
                            1.0 - self.fusion_alpha
                        ) * residual
                    else:
                        logits = (
                            self.fusion_alpha * visual_logits
                            + (1.0 - self.fusion_alpha) * calibrated_semantic
                        )
                else:
                    logits = (
                        self.fusion_alpha * visual_logits
                        + (1.0 - self.fusion_alpha) * semantic_logits
                    )
            if self.enable_class_evidence_fusion:
                if self.class_evidence_residual_scale is None:
                    raise RuntimeError("Missing class evidence residual scale")
                evidence_distribution = torch.softmax(
                    spectral.evidence_logits, dim=-1
                )
                patterns = knowledge_encoding.class_waveband_patterns
                pattern_norm = patterns.square().sum(dim=-1).sqrt().clamp_min(
                    torch.finfo(patterns.dtype).tiny
                )
                evidence_norm = evidence_distribution.square().sum(dim=-1).sqrt(
                ).clamp_min(torch.finfo(evidence_distribution.dtype).tiny)
                class_evidence_logits = (
                    evidence_distribution @ patterns.transpose(0, 1)
                ) / (evidence_norm.unsqueeze(-1) * pattern_norm.unsqueeze(0))
                logits = logits + torch.tanh(
                    self.class_evidence_residual_scale
                ) * class_evidence_logits
        if self.physical_group_head is not None:
            physical_group_logits = self.physical_group_head(spectral.features)
            if class_physical_group_ids is not None:
                group_ids = class_physical_group_ids.to(
                    device=logits.device, dtype=torch.long
                )
                if group_ids.shape != (self.num_classes,):
                    raise ValueError(
                        "class_physical_group_ids must have shape [num_classes]"
                    )
                if group_ids.min() < 0 or group_ids.max() >= self.physical_group_count:
                    raise ValueError("class physical group ID is out of range")
                if self.physical_group_residual_scale is None:
                    raise RuntimeError("Missing physical group residual scale")
                logits = logits + torch.tanh(
                    self.physical_group_residual_scale
                ) * physical_group_logits[:, group_ids]
                if self.enable_group_conditioned_fusion:
                    if self.group_gate_network is None:
                        raise RuntimeError("Missing group-conditioned gate network")
                    group_input = torch.cat(
                        (
                            F.normalize(fused, dim=-1),
                            F.normalize(spectral.features, dim=-1),
                        ),
                        dim=-1,
                    )
                    physical_group_gate = torch.sigmoid(
                        self.group_gate_network(group_input)
                    ).squeeze(-1)
                    group_log_probability = F.log_softmax(
                        physical_group_logits, dim=-1
                    )
                    logits = logits + physical_group_gate.unsqueeze(-1) * (
                        group_log_probability[:, group_ids]
                    )
            elif knowledge is not None:
                raise ValueError(
                    "Knowledge-conditioned physical group head requires class group IDs"
                )
        return ParallelPhySemOutput(
            logits=logits,
            visual_logits=visual_logits,
            semantic_logits=semantic_logits,
            class_evidence_logits=class_evidence_logits,
            physical_group_logits=physical_group_logits,
            preliminary_logits=visual.preliminary_logits,
            fused_features=fused,
            visual=visual,
            spectral=spectral,
            knowledge=knowledge_encoding,
            psb_msba=psb_output,
            semantic_gate=semantic_gate,
            physical_group_gate=physical_group_gate,
        )


def _initialize_adaptive_gate(
    layer: nn.Linear, *, initial_probability: float = 0.1
) -> None:
    """Initialize an adaptive residual gate at a chosen probability."""
    if not 0.0 < initial_probability < 1.0:
        raise ValueError("initial_probability must lie strictly between 0 and 1")
    nn.init.zeros_(layer.weight)
    logit = torch.logit(torch.tensor(float(initial_probability)))
    nn.init.constant_(layer.bias, float(logit))
