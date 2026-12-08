"""Model construction and reviewed knowledge loading for Toulouse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from physem.datasets import load_train_center_pca
from physem.knowledge import (
    FrozenTextEncoderSpec,
    knowledge_text_sequences,
    load_class_knowledge,
    load_frozen_text_embedding_cache,
    load_knowledge_sources,
    tensorize_reviewed_knowledge,
)
from physem.models import ParallelPhySemCenterMamba
from physem.utils.hashing import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _build_model(
    config: dict[str, Any], in_bands: int, num_classes: int
) -> ParallelPhySemCenterMamba:
    model = config["model"]
    projection_mean = None
    projection_components = None
    projection_metadata: dict[str, Any] | None = None
    empirical_anchor_spectra = None
    empirical_anchor_metadata: dict[str, Any] | None = None
    projection_config = model.get("visual_projection")
    if projection_config is not None:
        if not isinstance(projection_config, dict):
            raise TypeError("model.visual_projection must be a mapping")
        if projection_config.get("mode") != "train_center_pca":
            raise ValueError("Unsupported visual projection mode")
        artifact_value = projection_config.get("artifact")
        if not isinstance(artifact_value, str) or not artifact_value:
            raise ValueError("visual projection requires an artifact path")
        artifact_path = (PROJECT_ROOT / artifact_value).resolve()
        try:
            artifact_path.relative_to(PROJECT_ROOT)
        except ValueError as error:
            raise ValueError(
                "visual projection artifact must stay inside the project"
            ) from error
        projection, provenance = load_train_center_pca(artifact_path)
        expected_sha256 = projection_config.get("artifact_sha256")
        observed_sha256 = sha256_file(artifact_path)
        if expected_sha256 is not None and expected_sha256 != observed_sha256:
            raise ValueError("visual projection artifact hash differs from config")
        if projection.mean.size != in_bands:
            raise ValueError("visual projection input bands do not match the scene")
        expected_components = projection_config.get("components")
        if (
            expected_components is not None
            and int(expected_components) != projection.components.shape[0]
        ):
            raise ValueError("visual projection component count differs from config")
        projection_mean = torch.from_numpy(projection.mean.astype("float32"))
        projection_components = torch.from_numpy(
            projection.components.astype("float32")
        )
        projection_metadata = {
            "mode": "train_center_pca",
            "artifact": str(artifact_path.relative_to(PROJECT_ROOT)),
            "artifact_sha256": observed_sha256,
            "provenance": provenance,
        }
    anchor_config = model.get("empirical_anchor")
    if anchor_config is not None:
        if not isinstance(anchor_config, dict):
            raise TypeError("model.empirical_anchor must be a mapping")
        artifact_value = anchor_config.get("artifact")
        if not isinstance(artifact_value, str) or not artifact_value:
            raise ValueError("empirical anchor requires an artifact path")
        artifact_path = (PROJECT_ROOT / artifact_value).resolve()
        try:
            artifact_path.relative_to(PROJECT_ROOT)
        except ValueError as error:
            raise ValueError("empirical anchor artifact must stay in project") from error
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Empirical anchor artifact not found: {artifact_path}")
        with np.load(artifact_path, allow_pickle=False) as payload:
            anchors = np.asarray(payload["anchors"], dtype=np.float32)
            anchor_split = int(payload["split_index"])
            anchor_shots = int(payload["shots_per_class"])
            anchor_patch = int(payload["patch_size"])
            anchor_selection_sha = str(payload["selection_sha256"])
            anchor_split_sha = str(payload["split_sha256"])
        if anchors.shape != (num_classes, in_bands):
            raise ValueError("Empirical anchor shape does not match model")
        expected_sha = anchor_config.get("artifact_sha256")
        observed_sha = sha256_file(artifact_path)
        if expected_sha is not None and expected_sha != observed_sha:
            raise ValueError("Empirical anchor artifact hash differs from config")
        empirical_anchor_spectra = torch.from_numpy(anchors)
        empirical_anchor_metadata = {
            "mode": "train_center_mean_standardized",
            "artifact": str(artifact_path.relative_to(PROJECT_ROOT)),
            "artifact_sha256": observed_sha,
            "split_index": anchor_split,
            "shots_per_class": anchor_shots,
            "patch_size": anchor_patch,
            "selection_sha256": anchor_selection_sha,
            "split_sha256": anchor_split_sha,
        }
    built = ParallelPhySemCenterMamba(
        in_bands=in_bands,
        patch_size=int(config["dataset"]["patch_size"]),
        d_model=int(model["d_model"]),
        text_dim=int(model["text_dim"]),
        num_classes=num_classes,
        max_bands=int(model["max_bands"]),
        scale_kernels=tuple(model["scale_kernels"]),
        visual_backbone=model.get("visual_backbone", "legacy_center_scan"),
        visual_scan_backend=model["visual_scan_backend"],
        spectral_scan_backend=model["spectral_scan_backend"],
        visual_scan_layers=int(model["visual_scan_layers"]),
        spectral_scan_layers=int(model["spectral_scan_layers"]),
        use_band_position=bool(model.get("use_band_position", True)),
        psb_hidden_dim=int(model["psb_hidden_dim"]),
        pair_mode=model["pair_mode"],
        semantic_temperature=float(model.get("semantic_temperature", 0.07)),
        fusion_alpha=float(model.get("fusion_alpha", 0.5)),
        preliminary_residual=bool(model.get("preliminary_residual", False)),
        enable_agss=bool(model.get("enable_agss", True)),
        enable_semantic_fusion=bool(model.get("enable_semantic_fusion", True)),
        enable_semantic_boundary_router=bool(
            model.get("enable_semantic_boundary_router", True)
        ),
        metadata_residual_scale=float(
            model.get("metadata_residual_scale", 0.0)
        ),
        enable_class_evidence_fusion=bool(
            model.get("enable_class_evidence_fusion", False)
        ),
        physical_group_count=int(model.get("physical_group_count", 0)),
        enable_adaptive_semantic_gate=bool(
            model.get("enable_adaptive_semantic_gate", False)
        ),
        enable_adaptive_boundary_gate=bool(
            model.get("enable_adaptive_boundary_gate", False)
        ),
        enable_group_conditioned_fusion=bool(
            model.get("enable_group_conditioned_fusion", False)
        ),
        adaptive_gate_hidden_dim=int(
            model.get("adaptive_gate_hidden_dim", 64)
        ),
        adaptive_semantic_gate_init=float(
            model.get("adaptive_semantic_gate_init", 0.1)
        ),
        adaptive_boundary_gate_init=float(
            model.get("adaptive_boundary_gate_init", 0.1)
        ),
        enable_semantic_agreement_gate=bool(
            model.get("enable_semantic_agreement_gate", False)
        ),
        semantic_agreement_temperature=float(
            model.get("semantic_agreement_temperature", 0.25)
        ),
        semantic_probability_blend=bool(
            model.get("semantic_probability_blend", False)
        ),
        enable_semantic_classwise_gate=bool(
            model.get("enable_semantic_classwise_gate", False)
        ),
        semantic_fusion_mode=model.get("semantic_fusion_mode", "fixed"),
        boundary_router_fusion_mode=model.get(
            "boundary_router_fusion_mode", "replace"
        ),
        explicit_boundary_head=bool(model.get("explicit_boundary_head", False)),
        detach_attribute_selector=bool(
            model.get("detach_attribute_selector", False)
        ),
        agss_gamma=float(model.get("agss_gamma", 1.0)),
        agss_eta=float(model.get("agss_eta", 0.2)),
        agss_feature_scale=float(model.get("agss_feature_scale", 0.0)),
        agss_gate_mode=model.get("agss_gate_mode", "simplex"),
        agss_gate_max=float(model.get("agss_gate_max", 4.0)),
        agss_projection_init=model.get("agss_projection_init", "zero"),
        dropout=float(model["dropout"]),
        mamba_d_state=int(model["mamba_d_state"]),
        mamba_d_conv=int(model["mamba_d_conv"]),
        mamba_expand=int(model["mamba_expand"]),
        paper_spectral_group_width=int(model.get("paper_spectral_group_width", 8)),
        paper_fusion_reduction=int(model.get("paper_fusion_reduction", 2)),
        paper_normalization=model.get("paper_normalization", "batch"),
        paper_stem_normalization=model.get("paper_stem_normalization"),
        paper_context_normalization=model.get("paper_context_normalization"),
        visual_context_branch_mask=tuple(
            bool(value) for value in model.get(
                "visual_context_branch_mask", [True, True, True]
            )
        ),
        robust_embed_dim=int(model.get("robust_embed_dim", 128)),
        robust_depth=int(model.get("robust_depth", 6)),
        robust_heads=int(model.get("robust_heads", 8)),
        robust_kernel_size=int(model.get("robust_kernel_size", 3)),
        robust_keep_ratio=float(model.get("robust_keep_ratio", 0.4)),
        robust_group_num=int(model.get("robust_group_num", 4)),
        visual_projection_mean=projection_mean,
        visual_projection_components=projection_components,
        empirical_anchor_spectra=empirical_anchor_spectra,
        enable_empirical_anchor_fusion=bool(
            model.get("enable_empirical_anchor_fusion", False)
        ),
    )
    built.distinct_evidence_negatives = bool(
        model.get("distinct_evidence_negatives", False)
    )
    built.visual_projection_metadata = projection_metadata
    built.empirical_anchor_metadata = empirical_anchor_metadata
    return built


def _load_semantic_inputs(
    config: dict[str, Any], scene: Any, device: torch.device
) -> dict[str, Any] | None:
    """Load reviewed records and exact frozen caches when semantics are enabled."""
    if "knowledge" not in config:
        return None
    knowledge_config_path = PROJECT_ROOT / config["knowledge"]["config"]
    with knowledge_config_path.open("r", encoding="utf-8") as handle:
        knowledge_config = yaml.safe_load(handle)
    if not isinstance(knowledge_config, dict):
        raise TypeError("Knowledge config must be a mapping")
    if knowledge_config.get("scientific_use_enabled") is not True:
        raise ValueError("Toulouse training requires reviewed scientific knowledge mode")
    class_path = PROJECT_ROOT / knowledge_config["classes"]
    source_path = PROJECT_ROOT / knowledge_config["sources"]
    classes = load_class_knowledge(class_path)
    sources = load_knowledge_sources(source_path)
    knowledge = tensorize_reviewed_knowledge(
        classes,
        sources,
        scene.wavelength_nm,
        wavelength_trust_level=scene.wavelength_trust_level,
        require_stage4a_complete=True,
    )
    class_texts, attribute_texts = knowledge_text_sequences(classes)
    encoder = knowledge_config["text_encoder"]
    spec = FrozenTextEncoderSpec(
        model_id=encoder["model_id"],
        revision=encoder["revision"],
        pooling=encoder["pooling"],
        normalize=bool(encoder["normalize"]),
        max_length=int(encoder["max_length"]),
    )
    class_cache_path = PROJECT_ROOT / knowledge_config["embedding_cache"]["class"]
    attribute_cache_path = (
        PROJECT_ROOT / knowledge_config["embedding_cache"]["attribute"]
    )
    class_cache = load_frozen_text_embedding_cache(
        class_cache_path, class_texts, spec
    )
    attribute_cache = load_frozen_text_embedding_cache(
        attribute_cache_path, attribute_texts, spec
    )
    return {
        "knowledge": knowledge,
        "class_embeddings": class_cache.embeddings.to(device),
        "attribute_embeddings": attribute_cache.embeddings.to(device),
        "metadata": {
            "reviewed_classes_sha256": sha256_file(class_path),
            "reviewed_sources_sha256": sha256_file(source_path),
            "class_cache_sha256": sha256_file(class_cache_path),
            "attribute_cache_sha256": sha256_file(attribute_cache_path),
            "knowledge_config_sha256": sha256_file(knowledge_config_path),
            "reviewed_class_count": knowledge.num_classes,
            "reviewed_attribute_count": knowledge.num_attributes,
            "wavelength_trust_level": scene.wavelength_trust_level,
        },
    }
