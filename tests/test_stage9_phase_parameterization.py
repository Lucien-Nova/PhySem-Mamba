import argparse

import torch
from torch import nn

from scripts.train_toulouse_stage9 import _apply_cli_overrides, _configure_phase


class _DummyStage9Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.visual_branch = nn.Linear(1, 1)
        self.spectral_branch = nn.Module()
        self.spectral_branch.evidence_head = nn.Linear(1, 1)
        self.knowledge_encoder = nn.Linear(1, 1)
        self.branch_fusion = nn.Linear(1, 1)
        self.visual_head = nn.Linear(1, 1)
        self.prototype_projection = nn.Linear(1, 1)
        self.semantic_residual_scale = nn.Parameter(torch.zeros(()))
        self.boundary_router_residual_scale = nn.Parameter(torch.zeros(()))
        self.class_evidence_residual_scale = nn.Parameter(torch.zeros(()))
        self.physical_group_residual_scale = nn.Parameter(torch.zeros(()))


def test_alignment_phase_unfreezes_residual_module_parameters() -> None:
    model = _DummyStage9Model()
    _configure_phase(model, "wavelength_semantic_alignment")
    assert model.semantic_residual_scale.requires_grad
    assert model.boundary_router_residual_scale.requires_grad
    assert model.class_evidence_residual_scale.requires_grad
    assert model.physical_group_residual_scale.requires_grad


def test_visual_warmup_keeps_residual_module_parameters_frozen() -> None:
    model = _DummyStage9Model()
    _configure_phase(model, "visual_warmup")
    assert not model.semantic_residual_scale.requires_grad
    assert not model.boundary_router_residual_scale.requires_grad


def test_matched_ablation_losses_is_explicit_cli_override() -> None:
    config = {
        "project": {"scientific_result": False},
        "model": {},
        "dataset": {},
        "optimization": {"phases": []},
        "output": {},
    }
    args = argparse.Namespace(
        model_seed=None,
        split_index=None,
        shots_per_class=None,
        stop_after_phase=None,
        ablation_variant="a0",
        semantic_fusion_mode=None,
        fusion_alpha=None,
        agss_eta=None,
        agss_gamma=None,
        agss_gate_mode=None,
        agss_feature_scale=None,
        index_support_mode=None,
        physical_control=None,
        disable_band_position=False,
        enable_band_position=False,
        counterfactual_weight=None,
        counterfactual_margin=None,
        matched_ablation_losses=True,
        disable_agss=False,
        enable_class_evidence_fusion=False,
        distinct_evidence_negatives=False,
        visual_context_branch=None,
        patch_size=None,
        split_artifact_root=None,
        candidate_protocol=None,
        visual_pca_artifact=None,
        empirical_anchor_artifact=None,
        device=None,
        output_directory=None,
        log=None,
        report=None,
    )
    _apply_cli_overrides(config, args)
    assert config["project"]["matched_ablation_losses"] is True
    assert config["project"]["scientific_result"] is False


def test_physical_diagnostic_overrides_are_recorded() -> None:
    config = {
        "project": {"scientific_result": False},
        "model": {},
        "dataset": {},
        "optimization": {"phases": []},
        "output": {},
    }
    args = argparse.Namespace(
        model_seed=None,
        split_index=None,
        shots_per_class=None,
        stop_after_phase=None,
        ablation_variant=None,
        semantic_fusion_mode=None,
        fusion_alpha=None,
        agss_eta=None,
        agss_gamma=None,
        agss_gate_mode=None,
        agss_feature_scale=0.5,
        index_support_mode="uniform_proxy",
        physical_control=None,
        disable_band_position=False,
        enable_band_position=False,
        counterfactual_weight=None,
        counterfactual_margin=None,
        matched_ablation_losses=False,
        disable_agss=False,
        enable_class_evidence_fusion=False,
        distinct_evidence_negatives=False,
        visual_context_branch=None,
        patch_size=None,
        split_artifact_root=None,
        candidate_protocol=None,
        visual_pca_artifact=None,
        empirical_anchor_artifact=None,
        device=None,
        output_directory=None,
        log=None,
        report=None,
    )
    _apply_cli_overrides(config, args)
    assert config["model"]["agss_feature_scale"] == 0.5
    assert config["model"]["index_support_mode"] == "uniform_proxy"
