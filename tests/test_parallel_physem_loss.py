"""Complete classification, physics, prototype, and boundary objective tests."""

from __future__ import annotations

import pytest
import torch

from physem.knowledge import (
    ClassKnowledge,
    KnowledgeSource,
    SpectralAttribute,
    tensorize_reviewed_knowledge,
)
from physem.losses import PhySemLossWeights, parallel_physem_loss
from physem.models import ClassPairCurriculum, ParallelPhySemCenterMamba


def _fixture() -> tuple[
    ParallelPhySemCenterMamba, object, torch.Tensor, torch.Tensor, torch.Tensor
]:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    source = KnowledgeSource(
        source_id="source",
        title="Source",
        source_type="peer_reviewed",
        citation="Citation",
        url="https://example.org",
        verification_status="verified",
        verified_by="reviewer",
        verified_date="2026-08-11",
    )
    intervals = ((440.0, 520.0), (660.0, 750.0), (820.0, 880.0))
    records = tuple(
        ClassKnowledge(
            class_id=class_id,
            class_name=f"class-{class_id}",
            superclass="surface",
            material_attributes=("material",),
            biophysical_attributes=(),
            spectral_attributes=(
                SpectralAttribute(
                    text=f"attribute-{class_id}",
                    range_nm=interval,
                    response_type="absorption",
                    confidence=0.9,
                    source_id="source",
                ),
            ),
            spatial_attributes=("texture",),
            confusable_classes=tuple(other for other in range(3) if other != class_id),
            review_status="reviewed",
        )
        for class_id, interval in enumerate(intervals)
    )
    knowledge = tensorize_reviewed_knowledge(
        records, (source,), wavelengths, wavelength_trust_level="A"
    )
    model = ParallelPhySemCenterMamba(
        in_bands=4,
        patch_size=3,
        d_model=6,
        text_dim=5,
        num_classes=3,
        max_bands=8,
        scale_kernels=(1, 3),
        pair_mode="curriculum",
        curriculum=ClassPairCurriculum(0, 2),
        psb_hidden_dim=8,
    )
    return model, knowledge, wavelengths, torch.randn(3, 5), torch.randn(3, 5)


def test_complete_objective_is_finite_and_reaches_all_new_modules() -> None:
    torch.manual_seed(44001)
    model, knowledge, wavelengths, attributes, classes = _fixture()
    targets = torch.tensor([0, 1, 2])
    output = model(
        torch.randn(3, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=knowledge,
        attribute_text_embeddings=attributes,
        class_text_embeddings=classes,
        targets=targets,
        epoch=1,
    )
    objective = parallel_physem_loss(
        output,
        targets,
        boundary_mask=torch.tensor([True, False, True]),
    )
    for term in (
        objective.loss,
        objective.classification,
        objective.attribute,
        objective.evidence,
        objective.margin,
        objective.boundary,
        objective.prototype,
    ):
        assert torch.isfinite(term)
    assert objective.valid_evidence_samples == 3
    assert objective.valid_attribute_pairs == 3
    assert objective.valid_margin_samples == 3
    assert objective.boundary_samples == 2
    objective.loss.backward()
    assert model.spectral_branch.evidence_head.weight.grad is not None
    assert model.spectral_branch.agss.query_projection.weight.grad is not None
    assert model.knowledge_encoder.text_projection.weight.grad is not None
    assert model.psb_router.router[0].weight.grad is not None


def test_baseline_requires_explicitly_disabled_physical_weights() -> None:
    model, _, _, _, _ = _fixture()
    targets = torch.tensor([0, 1])
    output = model(torch.randn(2, 4, 3, 3), wavelength_mode="index_only")
    with pytest.raises(ValueError, match="require structured knowledge"):
        parallel_physem_loss(
            output,
            targets,
            boundary_mask=torch.tensor([True, False]),
        )
    baseline_weights = PhySemLossWeights(
        attribute=0.0,
        evidence=0.0,
        margin=0.0,
        boundary=0.0,
        prototype=0.0,
    )
    objective = parallel_physem_loss(output, targets, weights=baseline_weights)
    assert torch.equal(objective.loss, objective.classification)


def test_positive_boundary_weight_rejects_missing_sample_mask() -> None:
    model, knowledge, wavelengths, attributes, classes = _fixture()
    targets = torch.tensor([0, 1])
    output = model(
        torch.randn(2, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=knowledge,
        attribute_text_embeddings=attributes,
        class_text_embeddings=classes,
        targets=targets,
        epoch=0,
    )
    with pytest.raises(ValueError, match="requires boundary_mask"):
        parallel_physem_loss(output, targets)


def test_explicit_boundary_bce_reaches_boundary_head() -> None:
    model, knowledge, wavelengths, attributes, classes = _fixture()
    model.psb_router.explicit_boundary_head = True
    input_dim = (
        2 * model.d_model
        + model.d_model
        + model.psb_router.waveband_pattern_dim
    )
    model.psb_router.boundary_head = torch.nn.Sequential(
        torch.nn.Linear(input_dim, 8),
        torch.nn.GELU(),
        torch.nn.Linear(8, 1),
    )
    targets = torch.tensor([0, 1, 2])
    output = model(
        torch.randn(3, 4, 3, 3),
        wavelength_mode="exact",
        wavelengths_nm=wavelengths,
        knowledge=knowledge,
        attribute_text_embeddings=attributes,
        class_text_embeddings=classes,
        targets=targets,
        epoch=1,
    )
    objective = parallel_physem_loss(
        output,
        targets,
        boundary_mask=torch.tensor([True, False, True]),
    )
    objective.loss.backward()
    assert model.psb_router.boundary_head[0].weight.grad is not None
