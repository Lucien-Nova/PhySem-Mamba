"""Tensor contracts for source-audited structured class knowledge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from physem.knowledge.schema import (
    ClassKnowledge,
    KnowledgeSource,
    audit_knowledge_base,
    build_confusable_class_mask,
)
from physem.knowledge.sensor_mask import build_sensor_validity_mask


RESPONSE_TYPE_TO_ID = {
    "absorption": 0,
    "high_reflectance": 1,
    "low_reflectance": 2,
    "positive_slope": 3,
    "negative_slope": 4,
}


@dataclass(frozen=True)
class StructuredKnowledgeTensors:
    """Flattened, unpadded knowledge metadata in deterministic class order.

    Text is deliberately retained as text. A frozen, explicitly identified text
    encoder must create the embeddings consumed by the neural knowledge encoder;
    this class never substitutes random or hashed vectors for semantic evidence.
    """

    class_ids: torch.Tensor
    class_texts: tuple[str, ...]
    attribute_texts: tuple[str, ...]
    attribute_class_ids: torch.Tensor
    attribute_ranges_nm: torch.Tensor
    attribute_confidence: torch.Tensor
    response_type_ids: torch.Tensor
    sensor_valid_attributes: torch.Tensor
    confusable_mask: torch.Tensor
    wavelength_trust_level: str

    @property
    def num_classes(self) -> int:
        """Return the number of class records."""
        return int(self.class_ids.numel())

    @property
    def num_attributes(self) -> int:
        """Return the number of unpadded spectral attributes."""
        return int(self.attribute_class_ids.numel())


def tensorize_reviewed_knowledge(
    classes: Sequence[ClassKnowledge],
    sources: Sequence[KnowledgeSource],
    wavelengths_nm: Sequence[float] | torch.Tensor,
    *,
    wavelength_trust_level: str,
    require_stage4a_complete: bool = True,
) -> StructuredKnowledgeTensors:
    """Audit and flatten reviewed knowledge without inventing padding ranges.

    Physical tensorization is intentionally unavailable for an untrusted sensor.
    Every class must be reviewed even when the caller relaxes Stage 4A cardinality
    during an engineering test.
    """
    ordered = tuple(sorted(classes, key=lambda record: record.class_id))
    audit_knowledge_base(
        ordered,
        tuple(sources),
        require_stage4a_complete=require_stage4a_complete,
    )
    if not ordered or tuple(record.class_id for record in ordered) != tuple(
        range(len(ordered))
    ):
        raise ValueError("Knowledge class IDs must be contiguous and zero-based")
    if any(record.review_status != "reviewed" for record in ordered):
        raise ValueError("Physical knowledge tensorization requires reviewed classes")

    sensor_mask = build_sensor_validity_mask(
        ordered,
        wavelengths_nm,
        physical_experiments_enabled=True,
        wavelength_trust_level=wavelength_trust_level,
    )
    attribute_texts: list[str] = []
    attribute_class_ids: list[int] = []
    attribute_ranges: list[tuple[float, float]] = []
    attribute_confidence: list[float] = []
    response_type_ids: list[int] = []
    sensor_valid: list[bool] = []
    for record in ordered:
        class_mask = sensor_mask.for_class(record.class_id)
        for index, attribute in enumerate(record.spectral_attributes):
            attribute_texts.append(attribute.text)
            attribute_class_ids.append(record.class_id)
            attribute_ranges.append(attribute.range_nm)
            attribute_confidence.append(float(attribute.confidence))
            response_type_ids.append(RESPONSE_TYPE_TO_ID[attribute.response_type])
            sensor_valid.append(bool(class_mask[index]))
    if not attribute_texts:
        raise ValueError("Physical knowledge requires at least one spectral attribute")

    class_texts, ordered_attribute_texts = knowledge_text_sequences(ordered)
    if tuple(attribute_texts) != ordered_attribute_texts:
        raise AssertionError("Internal error: knowledge text order differs")
    return StructuredKnowledgeTensors(
        class_ids=torch.arange(len(ordered), dtype=torch.long),
        class_texts=class_texts,
        attribute_texts=tuple(attribute_texts),
        attribute_class_ids=torch.tensor(attribute_class_ids, dtype=torch.long),
        attribute_ranges_nm=torch.tensor(attribute_ranges, dtype=torch.float32),
        attribute_confidence=torch.tensor(attribute_confidence, dtype=torch.float32),
        response_type_ids=torch.tensor(response_type_ids, dtype=torch.long),
        sensor_valid_attributes=torch.tensor(sensor_valid, dtype=torch.bool),
        confusable_mask=build_confusable_class_mask(
            ordered, num_classes=len(ordered)
        ),
        wavelength_trust_level=wavelength_trust_level,
    )


def knowledge_text_sequences(
    classes: Sequence[ClassKnowledge],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return class and flattened spectral-attribute texts in class-ID order."""
    ordered = tuple(sorted(classes, key=lambda record: record.class_id))
    class_texts = tuple(_class_semantic_text(record) for record in ordered)
    attribute_texts = tuple(
        attribute.text
        for record in ordered
        for attribute in record.spectral_attributes
    )
    if not class_texts or not attribute_texts:
        raise ValueError("Knowledge texts require classes and spectral attributes")
    return class_texts, attribute_texts


def _class_semantic_text(record: ClassKnowledge) -> str:
    fields = (
        record.class_name,
        record.superclass,
        *record.material_attributes,
        *record.biophysical_attributes,
        *record.spatial_attributes,
    )
    return "; ".join(value.strip() for value in fields if value.strip())
