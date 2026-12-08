"""Audited knowledge tensorization and neural encoding tests."""

from __future__ import annotations

import pytest
import torch

from physem.knowledge import (
    ClassKnowledge,
    KnowledgeSource,
    SpectralAttribute,
    tensorize_reviewed_knowledge,
)
from physem.models import (
    StructuredKnowledgeEncoder,
    class_mixture_attribute_weights,
)


def _source() -> KnowledgeSource:
    return KnowledgeSource(
        source_id="verified-source",
        title="Measured spectral source",
        source_type="peer_reviewed",
        citation="Author (2025)",
        url="https://example.org/source",
        verification_status="verified",
        verified_by="human-reviewer",
        verified_date="2026-08-11",
    )


def _classes(*, draft: bool = False) -> tuple[ClassKnowledge, ...]:
    ranges = ((450.0, 520.0), (680.0, 740.0), (1300.0, 1400.0))
    records = []
    for class_id, interval in enumerate(ranges):
        records.append(
            ClassKnowledge(
                class_id=class_id,
                class_name=f"class-{class_id}",
                superclass="material",
                material_attributes=(f"material-{class_id}",),
                biophysical_attributes=(),
                spectral_attributes=(
                    SpectralAttribute(
                        text=f"attribute-{class_id}",
                        range_nm=interval,
                        response_type="absorption",
                        confidence=0.6 + 0.1 * class_id,
                        source_id="verified-source",
                    ),
                ),
                spatial_attributes=(f"shape-{class_id}",),
                confusable_classes=tuple(
                    other for other in range(3) if other != class_id
                ),
                review_status="draft" if draft else "reviewed",
            )
        )
    return tuple(records)


def test_tensorization_requires_reviewed_records_and_preserves_flat_order() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    bundle = tensorize_reviewed_knowledge(
        tuple(reversed(_classes())),
        (_source(),),
        wavelengths,
        wavelength_trust_level="A",
    )
    assert bundle.class_texts[0].startswith("class-0; material")
    assert bundle.attribute_texts == ("attribute-0", "attribute-1", "attribute-2")
    assert bundle.attribute_class_ids.tolist() == [0, 1, 2]
    assert bundle.sensor_valid_attributes.tolist() == [True, True, False]
    assert bundle.confusable_mask.sum().item() == 6

    with pytest.raises(ValueError, match="requires reviewed"):
        tensorize_reviewed_knowledge(
            _classes(draft=True),
            (_source(),),
            wavelengths,
            wavelength_trust_level="A",
            require_stage4a_complete=False,
        )


def test_encoder_builds_tokens_prototypes_and_normalized_sensor_patterns() -> None:
    torch.manual_seed(41001)
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    bundle = tensorize_reviewed_knowledge(
        _classes(), (_source(),), wavelengths, wavelength_trust_level="A"
    )
    module = StructuredKnowledgeEncoder(text_dim=6, d_model=8)
    attributes = torch.randn(3, 6, requires_grad=True)
    classes = torch.randn(3, 6, requires_grad=True)
    output = module(
        bundle,
        attribute_text_embeddings=attributes,
        class_text_embeddings=classes,
        wavelengths_nm=wavelengths,
    )
    assert output.attribute_tokens.shape == (3, 8)
    assert output.class_prototypes.shape == (3, 8)
    assert output.class_waveband_patterns.shape == (3, 4)
    assert output.valid_attributes.tolist() == [True, True, False]
    assert torch.allclose(output.class_waveband_patterns[:2].sum(-1), torch.ones(2))
    assert torch.equal(output.class_waveband_patterns[2], torch.zeros(4))
    output.class_prototypes.square().mean().backward()
    assert attributes.grad is not None and attributes.grad.abs().sum() > 0
    assert classes.grad is not None and classes.grad.abs().sum() > 0


def test_predicted_class_mixture_selects_attributes_without_target_ids() -> None:
    wavelengths = torch.tensor([430.0, 500.0, 700.0, 900.0])
    bundle = tensorize_reviewed_knowledge(
        _classes(), (_source(),), wavelengths, wavelength_trust_level="A"
    )
    encoding = StructuredKnowledgeEncoder(text_dim=4, d_model=5)(
        bundle,
        attribute_text_embeddings=torch.randn(3, 4),
        class_text_embeddings=torch.randn(3, 4),
        wavelengths_nm=wavelengths,
    )
    probabilities = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    weights = class_mixture_attribute_weights(probabilities, encoding)
    assert weights.shape == (2, 3)
    assert weights[0, 0] > 0 and torch.equal(weights[0, 1:], torch.zeros(2))
    assert weights[1, 1] > 0 and weights[1, 0] == 0
    assert weights[:, 2].sum() == 0

    with pytest.raises(ValueError, match="positive mass"):
        class_mixture_attribute_weights(torch.zeros(1, 3), encoding)
