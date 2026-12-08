"""Conditionally reviewed family-level physical knowledge for WHU-Hi HongHu."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence

import torch

from physem.knowledge.tensors import RESPONSE_TYPE_TO_ID, StructuredKnowledgeTensors


_GROUP_ATTRIBUTES = {
    "bare_or_dry_ground": (
        ("Broad bare or dry material VNIR reflectance may rise toward longer wavelengths; moisture, residue, mineralogy and shadow make this a soft cue.", (500.0, 900.0), "positive_slope", 0.40),
    ),
    "built_surface": (
        ("Built surfaces have material-dependent VNIR brightness; a broadly dark response is only a conditional material-family cue.", (450.0, 900.0), "low_reflectance", 0.40),
    ),
    "covered_mixed_vegetation": (
        ("Film-covered vegetation may retain an attenuated red chlorophyll absorption cue under polymer, soil and shadow mixing.", (640.0, 680.0), "absorption", 0.35),
        ("Film-covered vegetation may retain an attenuated broad red-to-NIR transition under polymer and background mixing.", (680.0, 750.0), "positive_slope", 0.35),
        ("Film-covered vegetation can show a weakened NIR scattering platform because of transmission and specular effects.", (760.0, 900.0), "high_reflectance", 0.30),
    ),
    "green_vegetation": (
        ("Green vegetation has a broad chlorophyll absorption cue in the red region, with depth uncertain across canopy and acquisition conditions.", (640.0, 680.0), "absorption", 0.60),
        ("Green vegetation has a broad red-to-NIR transition, without a class-specific fixed red-edge position or slope.", (680.0, 750.0), "positive_slope", 0.60),
        ("Green vegetation commonly has elevated NIR scattering, with magnitude uncertain across canopy, soil, stress and shadow.", (760.0, 900.0), "high_reflectance", 0.55),
    ),
}


def honghu_family_text_sequences(
    supervision_path: str | Path,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return 22 interface rows containing only four unique physical-group texts."""
    payload = _load_and_validate(supervision_path)
    class_texts: list[str] = []
    attribute_texts: list[str] = []
    for mapping in payload["class_mapping"]:
        group = mapping["physical_evidence_group"]
        class_texts.append(f"HongHu physical evidence group: {group.replace('_', ' ')}")
        attribute_texts.extend(item[0] for item in _GROUP_ATTRIBUTES[group])
    return tuple(class_texts), tuple(attribute_texts)


def tensorize_honghu_family_knowledge(
    supervision_path: str | Path,
    wavelengths_nm: Sequence[float] | torch.Tensor,
) -> StructuredKnowledgeTensors:
    """Build a 22-class model interface with strictly family-level evidence.

    Fine class names and task-family names deliberately do not enter the tensors.
    Classes in the same physical group receive identical text and wavelength priors.
    """
    payload = _load_and_validate(supervision_path)
    wavelengths = torch.as_tensor(wavelengths_nm, dtype=torch.float32)
    if wavelengths.ndim != 1 or wavelengths.numel() < 2:
        raise ValueError("HongHu wavelengths must be a one-dimensional vector")
    if not torch.isfinite(wavelengths).all() or not torch.all(wavelengths[1:] > wavelengths[:-1]):
        raise ValueError("HongHu wavelengths must be finite and strictly increasing")
    class_texts, attribute_texts = honghu_family_text_sequences(supervision_path)
    class_ids: list[int] = []
    ranges: list[tuple[float, float]] = []
    confidences: list[float] = []
    response_ids: list[int] = []
    valid: list[bool] = []
    group_ids = []
    low, high = float(wavelengths[0]), float(wavelengths[-1])
    for mapping in payload["class_mapping"]:
        class_id = int(mapping["class_id"])
        group = mapping["physical_evidence_group"]
        group_ids.append(int(mapping["physical_evidence_group_id"]))
        for _, interval, response, confidence in _GROUP_ATTRIBUTES[group]:
            class_ids.append(class_id)
            ranges.append(interval)
            confidences.append(confidence)
            response_ids.append(RESPONSE_TYPE_TO_ID[response])
            valid.append(interval[0] >= low and interval[1] <= high)
    group_tensor = torch.tensor(group_ids)
    confusable = group_tensor[:, None] != group_tensor[None, :]
    return StructuredKnowledgeTensors(
        class_ids=torch.arange(22, dtype=torch.long),
        class_texts=class_texts,
        attribute_texts=attribute_texts,
        attribute_class_ids=torch.tensor(class_ids, dtype=torch.long),
        attribute_ranges_nm=torch.tensor(ranges, dtype=torch.float32),
        attribute_confidence=torch.tensor(confidences, dtype=torch.float32),
        response_type_ids=torch.tensor(response_ids, dtype=torch.long),
        sensor_valid_attributes=torch.tensor(valid, dtype=torch.bool),
        confusable_mask=confusable,
        wavelength_trust_level="A",
    )


def swap_honghu_physical_groups(
    knowledge: StructuredKnowledgeTensors,
    supervision_path: str | Path,
) -> StructuredKnowledgeTensors:
    """Return a deterministic four-group derangement negative control."""
    payload = _load_and_validate(supervision_path)
    mappings = payload["class_mapping"]
    group_count = int(payload["physical_evidence_group_count"])
    source_by_group: dict[int, int] = {}
    for mapping in mappings:
        source_by_group.setdefault(
            int(mapping["physical_evidence_group_id"]), int(mapping["class_id"])
        )
    # Rebuild by concatenating a swapped source group for every fine class.
    indices = []
    owners = []
    for mapping in mappings:
        destination = int(mapping["class_id"])
        source_group = (int(mapping["physical_evidence_group_id"]) + 1) % group_count
        source_class = source_by_group[source_group]
        selected = torch.nonzero(knowledge.attribute_class_ids == source_class).flatten()
        indices.extend(selected.tolist())
        owners.extend([destination] * selected.numel())
    index = torch.tensor(indices, dtype=torch.long)
    return replace(
        knowledge,
        attribute_texts=tuple(knowledge.attribute_texts[i] for i in indices),
        attribute_class_ids=torch.tensor(owners, dtype=torch.long),
        attribute_ranges_nm=knowledge.attribute_ranges_nm[index],
        attribute_confidence=knowledge.attribute_confidence[index],
        response_type_ids=knowledge.response_type_ids[index],
        sensor_valid_attributes=knowledge.sensor_valid_attributes[index],
    )


def _load_and_validate(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("status") != "conditionally_approved_family_level":
        raise ValueError("HongHu family supervision is not conditionally approved")
    mappings = payload.get("class_mapping", [])
    if len(mappings) != 22 or [item.get("class_id") for item in mappings] != list(range(22)):
        raise ValueError("HongHu family mapping must contain ordered class IDs 0--21")
    if any(item.get("fine_label_physical_supervision") is not False for item in mappings):
        raise ValueError("Fine-label HongHu physical supervision must remain disabled")
    unknown = {item["physical_evidence_group"] for item in mappings} - set(_GROUP_ATTRIBUTES)
    if unknown:
        raise ValueError(f"Unsupported HongHu physical groups: {sorted(unknown)}")
    return payload
