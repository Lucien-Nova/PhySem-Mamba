"""Strict Stage 4 knowledge records with source and review-state auditing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
from typing import Any, Literal

import torch


ResponseType = Literal[
    "absorption",
    "high_reflectance",
    "low_reflectance",
    "positive_slope",
    "negative_slope",
]
ReviewStatus = Literal["draft", "reviewed", "rejected"]
SourceType = Literal[
    "peer_reviewed",
    "official_documentation",
    "book",
    "dataset_documentation",
    "llm_draft",
]
VerificationStatus = Literal["draft", "verified", "rejected"]

_RESPONSE_TYPES = frozenset(
    {
        "absorption",
        "high_reflectance",
        "low_reflectance",
        "positive_slope",
        "negative_slope",
    }
)
_REVIEW_STATUSES = frozenset({"draft", "reviewed", "rejected"})
_SOURCE_TYPES = frozenset(
    {
        "peer_reviewed",
        "official_documentation",
        "book",
        "dataset_documentation",
        "llm_draft",
    }
)
_VERIFICATION_STATUSES = frozenset({"draft", "verified", "rejected"})


class KnowledgeValidationError(ValueError):
    """Raised when knowledge or its provenance violates Stage 4 rules."""


@dataclass(frozen=True)
class SpectralAttribute:
    """One source-linked wavelength-level attribute."""

    text: str
    range_nm: tuple[float, float]
    response_type: ResponseType
    confidence: float
    source_id: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SpectralAttribute":
        """Parse one attribute without accepting unknown fields."""
        _require_exact_fields(
            payload,
            {"text", "range_nm", "response_type", "confidence", "source_id"},
            "spectral attribute",
        )
        range_payload = payload["range_nm"]
        if not isinstance(range_payload, list) or len(range_payload) != 2:
            raise KnowledgeValidationError("range_nm must be [minimum, maximum]")
        attribute = cls(
            text=payload["text"],
            range_nm=(range_payload[0], range_payload[1]),
            response_type=payload["response_type"],
            confidence=payload["confidence"],
            source_id=payload["source_id"],
        )
        attribute.validate()
        return attribute

    def validate(self) -> None:
        """Validate wavelength range, response vocabulary, and provenance key."""
        _require_nonempty_string("spectral attribute text", self.text)
        _require_nonempty_string("source_id", self.source_id)
        low, high = self.range_nm
        for value in (low, high):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise KnowledgeValidationError(
                    "range_nm values must be finite and strictly positive"
                )
        if float(low) >= float(high):
            raise KnowledgeValidationError("range_nm must satisfy minimum < maximum")
        if self.response_type not in _RESPONSE_TYPES:
            raise KnowledgeValidationError(
                f"response_type must be one of {sorted(_RESPONSE_TYPES)}"
            )
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise KnowledgeValidationError("confidence must be finite and in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        """Return the execution-plan JSON representation."""
        return {
            "text": self.text,
            "range_nm": [float(value) for value in self.range_nm],
            "response_type": self.response_type,
            "confidence": float(self.confidence),
            "source_id": self.source_id,
        }


@dataclass(frozen=True)
class ClassKnowledge:
    """Validated execution-plan knowledge for one zero-based class ID."""

    class_id: int
    class_name: str
    superclass: str
    material_attributes: tuple[str, ...]
    biophysical_attributes: tuple[str, ...]
    spectral_attributes: tuple[SpectralAttribute, ...]
    spatial_attributes: tuple[str, ...]
    confusable_classes: tuple[int, ...]
    review_status: ReviewStatus

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ClassKnowledge":
        """Parse a strict class record matching the frozen Stage 4 schema."""
        _require_exact_fields(
            payload,
            {
                "class_id",
                "class_name",
                "superclass",
                "material_attributes",
                "biophysical_attributes",
                "spectral_attributes",
                "spatial_attributes",
                "confusable_classes",
                "review_status",
            },
            "class knowledge",
        )
        spectral_payload = payload["spectral_attributes"]
        if not isinstance(spectral_payload, list):
            raise KnowledgeValidationError("spectral_attributes must be an array")
        record = cls(
            class_id=payload["class_id"],
            class_name=payload["class_name"],
            superclass=payload["superclass"],
            material_attributes=_string_tuple(
                "material_attributes", payload["material_attributes"]
            ),
            biophysical_attributes=_string_tuple(
                "biophysical_attributes", payload["biophysical_attributes"]
            ),
            spectral_attributes=tuple(
                SpectralAttribute.from_dict(item) for item in spectral_payload
            ),
            spatial_attributes=_string_tuple(
                "spatial_attributes", payload["spatial_attributes"]
            ),
            confusable_classes=_integer_tuple(
                "confusable_classes", payload["confusable_classes"]
            ),
            review_status=payload["review_status"],
        )
        record.validate()
        return record

    def validate(self) -> None:
        """Validate record-local types and duplicate/self-reference guards."""
        if (
            isinstance(self.class_id, bool)
            or not isinstance(self.class_id, int)
            or self.class_id < 0
        ):
            raise KnowledgeValidationError("class_id must be a non-negative integer")
        _require_nonempty_string("class_name", self.class_name)
        _require_nonempty_string("superclass", self.superclass)
        for attribute in self.spectral_attributes:
            attribute.validate()
        if self.class_id in self.confusable_classes:
            raise KnowledgeValidationError("A class cannot list itself as confusable")
        if self.review_status not in _REVIEW_STATUSES:
            raise KnowledgeValidationError(
                f"review_status must be one of {sorted(_REVIEW_STATUSES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical JSON-compatible class record."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "superclass": self.superclass,
            "material_attributes": list(self.material_attributes),
            "biophysical_attributes": list(self.biophysical_attributes),
            "spectral_attributes": [
                attribute.to_dict() for attribute in self.spectral_attributes
            ],
            "spatial_attributes": list(self.spatial_attributes),
            "confusable_classes": list(self.confusable_classes),
            "review_status": self.review_status,
        }


@dataclass(frozen=True)
class KnowledgeSource:
    """One source-registry entry used by spectral attributes."""

    source_id: str
    title: str
    source_type: SourceType
    citation: str
    url: str
    verification_status: VerificationStatus
    verified_by: str | None
    verified_date: str | None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KnowledgeSource":
        """Parse and validate a source-registry record."""
        _require_exact_fields(
            payload,
            {
                "source_id",
                "title",
                "source_type",
                "citation",
                "url",
                "verification_status",
                "verified_by",
                "verified_date",
            },
            "knowledge source",
        )
        source = cls(**payload)
        source.validate()
        return source

    def validate(self) -> None:
        """Enforce explicit human verification and LLM-draft isolation."""
        for field, value in (
            ("source_id", self.source_id),
            ("title", self.title),
            ("citation", self.citation),
            ("url", self.url),
        ):
            _require_nonempty_string(field, value)
        if self.source_type not in _SOURCE_TYPES:
            raise KnowledgeValidationError(
                f"source_type must be one of {sorted(_SOURCE_TYPES)}"
            )
        if self.verification_status not in _VERIFICATION_STATUSES:
            raise KnowledgeValidationError(
                "verification_status must be draft, verified, or rejected"
            )
        if self.source_type == "llm_draft" and self.verification_status == "verified":
            raise KnowledgeValidationError("An LLM draft cannot be a verified source")
        if self.verification_status == "verified":
            _require_nonempty_string("verified_by", self.verified_by)
            _validate_iso_date("verified_date", self.verified_date)
        elif self.verified_by is not None or self.verified_date is not None:
            raise KnowledgeValidationError(
                "Only verified sources may contain verified_by/verified_date"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical JSON-compatible source record."""
        return {
            "source_id": self.source_id,
            "title": self.title,
            "source_type": self.source_type,
            "citation": self.citation,
            "url": self.url,
            "verification_status": self.verification_status,
            "verified_by": self.verified_by,
            "verified_date": self.verified_date,
        }


@dataclass(frozen=True)
class KnowledgeAudit:
    """Summary of a completed cross-record knowledge audit."""

    class_count: int
    spectral_attribute_count: int
    referenced_source_count: int
    reviewed_class_count: int
    stage4a_complete: bool


def load_class_knowledge(path: str | Path) -> tuple[ClassKnowledge, ...]:
    """Load one class object or an array of class objects from JSON."""
    payload = _read_json(path)
    items = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(item, dict) for item in items):
        raise KnowledgeValidationError("Class knowledge JSON must contain objects")
    return tuple(ClassKnowledge.from_dict(item) for item in items)


def load_knowledge_sources(path: str | Path) -> tuple[KnowledgeSource, ...]:
    """Load a JSON array containing the knowledge-source registry."""
    payload = _read_json(path)
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) for item in payload
    ):
        raise KnowledgeValidationError("Knowledge source registry must be an array")
    sources = tuple(KnowledgeSource.from_dict(item) for item in payload)
    source_ids = [source.source_id for source in sources]
    if len(set(source_ids)) != len(source_ids):
        raise KnowledgeValidationError("Knowledge source IDs must be unique")
    return sources


def audit_knowledge_base(
    classes: tuple[ClassKnowledge, ...] | list[ClassKnowledge],
    sources: tuple[KnowledgeSource, ...] | list[KnowledgeSource],
    *,
    expected_class_names: tuple[str, ...] | list[str] | None = None,
    require_stage4a_complete: bool = False,
) -> KnowledgeAudit:
    """Audit cross-class IDs, sources, review state, and Stage 4A cardinality."""
    if not classes:
        raise KnowledgeValidationError("Knowledge base must contain classes")
    for record in classes:
        record.validate()
    for source in sources:
        source.validate()
    class_ids = [record.class_id for record in classes]
    class_names = [record.class_name for record in classes]
    if len(set(class_ids)) != len(class_ids):
        raise KnowledgeValidationError("class_id values must be unique")
    if len(set(class_names)) != len(class_names):
        raise KnowledgeValidationError("class_name values must be unique")
    id_set = set(class_ids)
    for record in classes:
        missing_confusables = set(record.confusable_classes) - id_set
        if missing_confusables:
            raise KnowledgeValidationError(
                f"Class {record.class_id} references unknown confusable IDs: "
                f"{sorted(missing_confusables)}"
            )

    if expected_class_names is not None:
        expected = tuple(expected_class_names)
        observed_by_id = tuple(
            record.class_name for record in sorted(classes, key=lambda item: item.class_id)
        )
        if class_ids and sorted(class_ids) != list(range(len(expected))):
            raise KnowledgeValidationError(
                "Expected dataset class IDs must be contiguous and zero-based"
            )
        if observed_by_id != expected:
            raise KnowledgeValidationError(
                "Knowledge class names/IDs do not match the dataset mapping"
            )

    source_map = {source.source_id: source for source in sources}
    if len(source_map) != len(sources):
        raise KnowledgeValidationError("Knowledge source IDs must be unique")
    referenced: set[str] = set()
    spectral_count = 0
    reviewed_count = 0
    for record in classes:
        if record.review_status == "reviewed":
            reviewed_count += 1
        for attribute in record.spectral_attributes:
            spectral_count += 1
            referenced.add(attribute.source_id)
            source = source_map.get(attribute.source_id)
            if source is None:
                raise KnowledgeValidationError(
                    f"Unknown source_id {attribute.source_id!r} in class {record.class_id}"
                )
            if record.review_status == "reviewed" and (
                source.source_type == "llm_draft"
                or source.verification_status != "verified"
            ):
                raise KnowledgeValidationError(
                    "Reviewed class knowledge may use only human-verified, non-LLM sources"
                )
        if require_stage4a_complete:
            _validate_stage4a_record(record)

    stage4a_complete = all(
        record.review_status == "reviewed"
        and 1 <= len(record.spectral_attributes) <= 3
        and 1 <= len(record.spatial_attributes) <= 2
        and 2 <= len(record.confusable_classes) <= 5
        for record in classes
    )
    return KnowledgeAudit(
        class_count=len(classes),
        spectral_attribute_count=spectral_count,
        referenced_source_count=len(referenced),
        reviewed_class_count=reviewed_count,
        stage4a_complete=stage4a_complete,
    )


def build_confusable_class_mask(
    classes: tuple[ClassKnowledge, ...] | list[ClassKnowledge],
    *,
    num_classes: int,
) -> torch.Tensor:
    """Build the directed class-pair mask consumed by GT hard-negative routing."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least two")
    if len(classes) != num_classes:
        raise KnowledgeValidationError(
            "Confusable mask requires one knowledge record per class"
        )
    ids = [record.class_id for record in classes]
    if sorted(ids) != list(range(num_classes)):
        raise KnowledgeValidationError(
            "Confusable mask requires contiguous zero-based class IDs"
        )
    mask = torch.zeros((num_classes, num_classes), dtype=torch.bool)
    for record in classes:
        record.validate()
        for confusable_id in record.confusable_classes:
            if confusable_id >= num_classes:
                raise KnowledgeValidationError(
                    f"Class {record.class_id} references unknown confusable ID "
                    f"{confusable_id}"
                )
            mask[record.class_id, confusable_id] = True
    if torch.diagonal(mask).any():
        raise KnowledgeValidationError("Confusable class mask cannot contain self-pairs")
    return mask


def _validate_stage4a_record(record: ClassKnowledge) -> None:
    if record.review_status != "reviewed":
        raise KnowledgeValidationError("Stage 4A complete records must be reviewed")
    if not 1 <= len(record.spectral_attributes) <= 3:
        raise KnowledgeValidationError(
            "Stage 4A requires 1-3 spectral attributes per class"
        )
    if not 1 <= len(record.spatial_attributes) <= 2:
        raise KnowledgeValidationError(
            "Stage 4A requires 1-2 spatial attributes per class"
        )
    if not 2 <= len(record.confusable_classes) <= 5:
        raise KnowledgeValidationError(
            "Stage 4A requires 2-5 confusable classes per class"
        )


def _read_json(path: str | Path) -> Any:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Knowledge JSON not found: {resolved}")
    try:
        return json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise KnowledgeValidationError(f"Invalid knowledge JSON: {resolved}") from error


def _require_exact_fields(
    payload: object, required: set[str], record_name: str
) -> None:
    if not isinstance(payload, dict):
        raise KnowledgeValidationError(f"{record_name} must be an object")
    missing = sorted(required - payload.keys())
    unknown = sorted(payload.keys() - required)
    if missing:
        raise KnowledgeValidationError(f"Missing {record_name} fields: {missing}")
    if unknown:
        raise KnowledgeValidationError(f"Unknown {record_name} fields: {unknown}")


def _require_nonempty_string(field: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeValidationError(f"{field} must be a non-empty string")


def _string_tuple(field: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise KnowledgeValidationError(f"{field} must be an array")
    for item in value:
        _require_nonempty_string(f"{field} item", item)
    if len(set(value)) != len(value):
        raise KnowledgeValidationError(f"{field} must not contain duplicates")
    return tuple(value)


def _integer_tuple(field: str, value: object) -> tuple[int, ...]:
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in value
    ):
        raise KnowledgeValidationError(
            f"{field} must be an array of non-negative integers"
        )
    if len(set(value)) != len(value):
        raise KnowledgeValidationError(f"{field} must not contain duplicates")
    return tuple(value)


def _validate_iso_date(field: str, value: object) -> None:
    _require_nonempty_string(field, value)
    try:
        date.fromisoformat(value)  # type: ignore[arg-type]
    except ValueError as error:
        raise KnowledgeValidationError(f"{field} must use YYYY-MM-DD") from error
