"""Integrated M-A visual, spectral, knowledge, and PSB routing tests."""

from __future__ import annotations

import torch

from physem.knowledge import (
    ClassKnowledge,
    KnowledgeSource,
    SpectralAttribute,
    tensorize_reviewed_knowledge,
)
from physem.models import (
    ClassPairCurriculum,
    ParallelPhySemCenterMamba,
)


def _knowledge(wavelengths: torch.Tensor):
    source = KnowledgeSource(
        source_id="source",
        title="Verified source",
        source_type="peer_reviewed",
        citation="Citation",
        url="https://example.org",
        verification_status="verified",
        verified_by="reviewer",
        verified_date="2026-08-11",
    )
    intervals = ((440.0, 520.0), (660.0, 750.0), (1200.0, 1300.0))
    records = tuple(
        ClassKnowledge(
            class_id=class_id,
            class_name=f"class-{class_id}",
            superclass="surface",
            material_attributes=(f"material-{class_id}",),
            biophysical_attributes=(),
            spectral_attributes=(
                SpectralAttribute(
                    text=f"spectral-{class_id}",
                    range_nm=interval,
                    response_type="absorption",
                    confidence=0.8,
                    source_id="source",
                ),
            ),
            spatial_attributes=(f"spatial-{class_id}",),
            confusable_classes=tuple(other for other in range(3) if other != class_id),
            review_status="reviewed",
        )
        for class_id, interval in enumerate(intervals)
    )
    return tensorize_reviewed_knowledge(
        records, (source,), wavelengths, wavelength_trust_level="A"
    )


def _model() -> ParallelPhySemCenterMamba:
    return ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="curriculum",
        curriculum=ClassPairCurriculum(start_epoch=0, end_epoch=2),
        dropout=0.0,
    )


def test_full_parallel_model_connects_physical_and_boundary_routes() -> None:
    torch.manual_seed(43001)
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    knowledge = _knowledge(wavelengths)
    model = _model().train()
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=knowledge,
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
        targets=torch.tensor([0, 1]),
        epoch=0,
    )
    assert output.logits.shape == (2, 3)
    assert output.semantic_logits is not None
    assert output.knowledge is not None
    assert output.psb_msba is not None
    assert output.psb_msba.fused_features.shape == (2, 6, 3, 3)
    assert output.psb_msba.ground_truth_positive_ids is not None
    assert output.psb_msba.boundary_logits is None
    assert output.spectral.evidence_logits.shape == (2, 4)
    assert output.spectral.agss_gate.shape == (2, 4)
    assert not torch.equal(
        output.spectral.delta, output.spectral.modulated_delta
    )
    output.logits.square().mean().backward()
    required = (
        model.visual_branch.stem[0].weight.grad,
        model.spectral_branch.agss.query_projection.weight.grad,
        model.knowledge_encoder.text_projection.weight.grad,
        model.psb_router.router[0].weight.grad,
        model.branch_fusion[0].weight.grad,
    )
    assert all(gradient is not None for gradient in required)
    assert all(torch.isfinite(gradient).all() for gradient in required if gradient is not None)


def test_inference_uses_predicted_pairs_without_targets() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = _model().eval()
    with torch.no_grad():
        output = model(
            torch.randn(2, 4, 3, 3),
            wavelength_mode="exact",
            wavelengths_nm=wavelengths,
            knowledge=_knowledge(wavelengths),
            attribute_text_embeddings=torch.randn(3, 5),
            class_text_embeddings=torch.randn(3, 5),
        )
    assert output.psb_msba is not None
    assert output.psb_msba.ground_truth_positive_ids is None
    assert output.psb_msba.ground_truth_negative_ids is None
    assert output.psb_msba.curriculum_ratio == 1.0


def test_alignment_stage_bypasses_psb_but_keeps_physical_semantics() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = _model().train()
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=_knowledge(wavelengths),
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
        semantic_stage="alignment",
    )
    assert output.knowledge is not None
    assert output.semantic_logits is not None
    assert output.psb_msba is None
    assert not torch.equal(output.spectral.delta, output.spectral.modulated_delta)


def test_independent_ablation_switches_disable_only_targeted_routes() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="predicted_top2",
        enable_agss=False,
        enable_semantic_fusion=False,
        enable_semantic_boundary_router=False,
    )
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=_knowledge(wavelengths),
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
    )
    assert output.knowledge is not None
    assert output.semantic_logits is not None
    assert output.psb_msba is None
    torch.testing.assert_close(output.logits, output.visual_logits)
    assert torch.equal(output.spectral.delta, output.spectral.modulated_delta)
    assert torch.equal(output.spectral.agss_gate, torch.zeros(2, 4))


def test_explicit_boundary_head_requires_boundary_router() -> None:
    try:
        ParallelPhySemCenterMamba(
            in_bands=4,
            patch_size=3,
            d_model=6,
            text_dim=5,
            num_classes=3,
            max_bands=8,
            scale_kernels=(1, 3),
            visual_scan_backend="reference",
            spectral_scan_backend="reference",
            psb_hidden_dim=8,
            pair_mode="predicted_top2",
            enable_semantic_boundary_router=False,
            explicit_boundary_head=True,
        )
    except ValueError as error:
        assert "requires semantic boundary routing" in str(error)
    else:
        raise AssertionError("Invalid boundary configuration was accepted")


def test_zero_initialized_residual_fusions_exactly_degrade_and_receive_gradients() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="predicted_top2",
        semantic_fusion_mode="zero_init_residual",
        boundary_router_fusion_mode="zero_init_residual",
    )
    fusion_inputs: list[torch.Tensor] = []
    handle = model.branch_fusion.register_forward_pre_hook(
        lambda _module, args: fusion_inputs.append(args[0])
    )
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=_knowledge(wavelengths),
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
    )
    handle.remove()
    assert output.psb_msba is not None
    assert model.semantic_residual_scale is not None
    assert model.boundary_router_residual_scale is not None
    torch.testing.assert_close(fusion_inputs[0][:, :6], output.visual.pooled_features)
    torch.testing.assert_close(output.logits, output.visual_logits)
    output.logits.square().mean().backward()
    assert model.semantic_residual_scale.grad is not None
    assert model.boundary_router_residual_scale.grad is not None


def test_normalized_detached_semantic_fusion_preserves_visual_gradient_path() -> None:
    torch.manual_seed(43007)
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="predicted_top2",
        semantic_fusion_mode="normalized_detached",
        boundary_router_fusion_mode="zero_init_residual",
    ).train()
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=_knowledge(wavelengths),
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
    )
    output.logits.square().mean().backward()
    assert output.semantic_logits is not None
    assert model.branch_fusion[0].weight.grad is not None
    # The forward-only semantic correction must not send classification
    # gradients through the prototype projection.
    assert model.prototype_projection.weight.grad is None


def test_physical_controls_decouple_wat_and_support_coordinates() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    knowledge = _knowledge(wavelengths)
    model = _model().eval()
    patches = torch.randn(2, 4, 3, 3)
    embeddings = {
        "knowledge": knowledge,
        "attribute_text_embeddings": torch.randn(3, 5),
        "class_text_embeddings": torch.randn(3, 5),
    }
    with torch.no_grad():
        index = model(
            patches,
            wavelength_mode="index_only",
            support_wavelengths_nm=wavelengths,
            **embeddings,
        )
        permutation = torch.tensor([3, 1, 0, 2])
        shuffled = model(
            patches,
            wavelength_mode="shuffled",
            wavelengths_nm=wavelengths,
            wavelength_permutation=permutation,
            support_wavelengths_nm=wavelengths[permutation],
            **embeddings,
        )
    assert index.knowledge is not None and shuffled.knowledge is not None
    assert index.spectral.support.shape == shuffled.spectral.support.shape
    assert not torch.equal(index.spectral.tokens, shuffled.spectral.tokens)


def test_zero_initialized_class_evidence_fusion_degrades_and_gets_gradient() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="predicted_top2",
        enable_semantic_fusion=False,
        enable_semantic_boundary_router=False,
        enable_class_evidence_fusion=True,
    )
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=_knowledge(wavelengths),
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
    )
    assert output.class_evidence_logits is not None
    assert output.class_evidence_logits.shape == (2, 3)
    assert model.class_evidence_residual_scale is not None
    torch.testing.assert_close(output.logits, output.visual_logits)
    output.logits.square().mean().backward()
    assert model.class_evidence_residual_scale.grad is not None
    assert torch.isfinite(model.class_evidence_residual_scale.grad)


def test_no_knowledge_degrades_to_visual_msba_plus_spectral_baseline() -> None:
    output = _model()(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="index_only",
    )
    assert output.logits.shape == (2, 3)
    assert output.semantic_logits is None
    assert output.knowledge is None
    assert output.psb_msba is None
    assert torch.equal(output.spectral.agss_gate, torch.zeros(2, 4))
    assert torch.equal(output.spectral.delta, output.spectral.modulated_delta)


def test_paper_backbone_supplies_mscm_scales_to_parallel_model() -> None:
    model = ParallelPhySemCenterMamba(
        in_bands=8,
        patch_size=3,
        d_model=8,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3, 5),
        visual_backbone="paper_centermamba",
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="curriculum",
        curriculum=ClassPairCurriculum(start_epoch=0, end_epoch=2),
        mamba_d_state=4,
        paper_spectral_group_width=4,
    )
    output = model(torch.randn(2, 8, 3, 3), wavelength_mode="index_only")
    assert output.logits.shape == (2, 3)
    assert len(output.visual.multi_scale_features) == 3
    assert all(
        feature.shape == (2, 8, 3, 3)
        for feature in output.visual.multi_scale_features
    )
    output.logits.square().mean().backward()
    assert model.visual_branch.model.stem[0].weight.grad is not None


def test_train_center_pca_is_visual_only_and_checkpoint_persistent() -> None:
    mean = torch.tensor([1.0, 2.0, 3.0, 4.0])
    components = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]]
    )
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="predicted_top2",
        visual_projection_mean=mean,
        visual_projection_components=components,
    )
    patches = torch.randn(2, 4, 3, 3)
    expected = torch.einsum(
        "ob,nbhw->nohw", components, patches - mean.view(1, -1, 1, 1)
    )
    visual = model.visual_forward(patches)
    direct = model.visual_branch(expected)
    torch.testing.assert_close(visual.preliminary_logits, direct.preliminary_logits)
    output = model(patches, wavelength_mode="index_only")
    assert output.spectral.tokens.shape[1] == 4
    assert model.visual_in_bands == 2
    assert "visual_projection_mean" in model.state_dict()
    assert "visual_projection_components" in model.state_dict()


def test_model_without_visual_projection_keeps_legacy_state_dict_contract() -> None:
    model = _model()
    assert "visual_projection_mean" not in model.state_dict()
    assert "visual_projection_components" not in model.state_dict()


def test_parallel_hybrid_exposes_unfused_visual_experts() -> None:
    model = ParallelPhySemCenterMamba(
        in_bands=30,
        patch_size=3,
        d_model=8,
        text_dim=5,
        num_classes=3,
        max_bands=32,
        scale_kernels=(1, 3, 5),
        visual_backbone="paper_centermamba_dsformer_hybrid",
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="predicted_top2",
        mamba_d_state=4,
        paper_spectral_group_width=4,
        robust_embed_dim=32,
        robust_depth=1,
        robust_heads=2,
        robust_group_num=4,
    )
    experts = model.visual_expert_forward(torch.randn(2, 30, 3, 3))
    assert experts.token_features.shape == (2, 8)
    assert experts.center_features.shape == (2, 8)
    assert experts.token_logits.shape == (2, 3)
    assert experts.center_logits.shape == (2, 3)


def test_zero_initialized_preliminary_residual_preserves_visual_classifier() -> None:
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="curriculum",
        curriculum=ClassPairCurriculum(start_epoch=0, end_epoch=2),
        preliminary_residual=True,
    )
    output = model(torch.randn(2, 4, 3, 3), wavelength_mode="index_only")
    torch.testing.assert_close(output.visual_logits, output.preliminary_logits)
    assert torch.count_nonzero(model.visual_head.weight) == 0
    assert torch.count_nonzero(model.visual_head.bias) == 0


def test_explicit_boundary_head_uses_multi_scale_semantic_evidence() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        visual_scan_backend="reference",
        spectral_scan_backend="reference",
        psb_hidden_dim=8,
        pair_mode="curriculum",
        curriculum=ClassPairCurriculum(start_epoch=0, end_epoch=2),
        explicit_boundary_head=True,
    )
    output = model(
        torch.randn(3, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=_knowledge(wavelengths),
        attribute_text_embeddings=torch.randn(3, 5),
        class_text_embeddings=torch.randn(3, 5),
        targets=torch.tensor([0, 1, 2]),
        epoch=1,
    )
    assert output.psb_msba is not None
    assert output.psb_msba.boundary_logits is not None
    assert output.psb_msba.boundary_logits.shape == (3,)
