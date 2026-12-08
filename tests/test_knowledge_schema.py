"""Strict knowledge schema, provenance, and review-state tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from physem.knowledge import (
    ClassKnowledge,
    KnowledgeSource,
    KnowledgeValidationError,
    audit_knowledge_base,
    build_confusable_class_mask,
    load_class_knowledge,
    load_knowledge_sources,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _source_payload(
    source_id: str = "peer-001", *, source_type: str = "peer_reviewed"
) -> dict[str, object]:
    if source_type == "llm_draft":
        status, verifier, verified_date = "draft", None, None
    else:
        status, verifier, verified_date = "verified", "human-reviewer", "2026-08-10"
    return {
        "source_id": source_id,
        "title": "Audited spectral source",
        "source_type": source_type,
        "citation": "Author. Audited source. 2020.",
        "url": "https://example.org/audited-source",
        "verification_status": status,
        "verified_by": verifier,
        "verified_date": verified_date,
    }


def _class_payload(class_id: int, class_name: str) -> dict[str, object]:
    other_ids = [value for value in range(3) if value != class_id]
    return {
        "class_id": class_id,
        "class_name": class_name,
        "superclass": "vegetation",
        "material_attributes": [],
        "biophysical_attributes": [],
        "spectral_attributes": [
            {
                "text": "Source-supported absorption interval",
                "range_nm": [650.0, 680.0],
                "response_type": "absorption",
                "confidence": 0.9,
                "source_id": "peer-001",
            }
        ],
        "spatial_attributes": ["contiguous field texture"],
        "confusable_classes": other_ids,
        "review_status": "reviewed",
    }


def test_class_and_source_roundtrip_and_stage4a_audit(tmp_path: Path) -> None:
    classes = tuple(
        ClassKnowledge.from_dict(_class_payload(index, name))
        for index, name in enumerate(("a", "b", "c"))
    )
    sources = (KnowledgeSource.from_dict(_source_payload()),)
    audit = audit_knowledge_base(
        classes,
        sources,
        expected_class_names=("a", "b", "c"),
        require_stage4a_complete=True,
    )
    assert audit.class_count == 3
    assert audit.spectral_attribute_count == 3
    assert audit.referenced_source_count == 1
    assert audit.reviewed_class_count == 3
    assert audit.stage4a_complete

    class_path = tmp_path / "classes.json"
    source_path = tmp_path / "sources.json"
    class_path.write_text(
        json.dumps([record.to_dict() for record in classes]), encoding="utf-8"
    )
    source_path.write_text(
        json.dumps([source.to_dict() for source in sources]), encoding="utf-8"
    )
    assert load_class_knowledge(class_path) == classes
    assert load_knowledge_sources(source_path) == sources
    confusable = build_confusable_class_mask(classes, num_classes=3)
    assert confusable.dtype == torch.bool
    assert confusable.sum().item() == 6
    assert not confusable.diagonal().any()


def test_reviewed_class_cannot_use_llm_draft_source() -> None:
    payload = _class_payload(0, "a")
    payload["confusable_classes"] = []
    record = ClassKnowledge.from_dict(payload)
    source = KnowledgeSource.from_dict(
        _source_payload("peer-001", source_type="llm_draft")
    )
    with pytest.raises(KnowledgeValidationError, match="non-LLM"):
        audit_knowledge_base([record], [source])


def test_unknown_fields_ranges_and_dataset_mapping_are_rejected() -> None:
    unknown = _class_payload(0, "a")
    unknown["unreviewed_extra"] = True
    with pytest.raises(KnowledgeValidationError, match="Unknown"):
        ClassKnowledge.from_dict(unknown)

    invalid_range = _class_payload(0, "a")
    invalid_range["spectral_attributes"][0]["range_nm"] = [680.0, 650.0]  # type: ignore[index]
    with pytest.raises(KnowledgeValidationError, match="minimum < maximum"):
        ClassKnowledge.from_dict(invalid_range)

    classes = tuple(
        ClassKnowledge.from_dict(_class_payload(index, name))
        for index, name in enumerate(("a", "wrong", "c"))
    )
    with pytest.raises(KnowledgeValidationError, match="mapping"):
        audit_knowledge_base(
            classes,
            [KnowledgeSource.from_dict(_source_payload())],
            expected_class_names=("a", "b", "c"),
        )


def test_shipped_json_schemas_are_parseable_and_strict() -> None:
    class_schema = json.loads(
        (PROJECT_ROOT / "knowledge/schemas/class_knowledge.schema.json").read_text()
    )
    source_schema = json.loads(
        (PROJECT_ROOT / "knowledge/schemas/knowledge_source.schema.json").read_text()
    )
    assert class_schema["$schema"].endswith("2020-12/schema")
    assert class_schema["additionalProperties"] is False
    assert "source_id" in class_schema["$defs"]["spectralAttribute"]["required"]
    assert source_schema["additionalProperties"] is False
    assert "llm_draft" in source_schema["properties"]["source_type"]["enum"]
