from __future__ import annotations

import pytest
import torch

from physem.models.family_boundary import FamilyCompatibleMultiscaleAdapter


def _inputs():
    torch.manual_seed(48001)
    scales = tuple(torch.randn(3, 8, 5, 5) for _ in range(3))
    return scales, torch.randn(3, 22), torch.randn(3, 8)


def test_bv_is_visual_only() -> None:
    adapter = FamilyCompatibleMultiscaleAdapter(
        variant="bv", feature_dim=8, num_classes=22
    )
    scales, logits, spectral = _inputs()
    output = adapter(scales, logits, spectral)
    assert output.logits.shape == (3, 22)
    assert output.scale_weights.shape == (3, 3)
    assert output.physical_group_logits is None
    assert output.boundary_logits is None
    assert adapter.group_prototypes is None


def test_bg_uses_exactly_four_group_logits_and_prototypes() -> None:
    adapter = FamilyCompatibleMultiscaleAdapter(
        variant="bg", feature_dim=8, num_classes=22
    )
    scales, logits, spectral = _inputs()
    output = adapter(scales, logits, spectral)
    assert output.physical_group_logits.shape == (3, 4)
    assert adapter.group_prototypes.shape == (4, 8)
    assert output.boundary_logits is None


def test_be_adds_explicit_boundary_head_without_fine_class_semantics() -> None:
    adapter = FamilyCompatibleMultiscaleAdapter(
        variant="be", feature_dim=8, num_classes=22
    )
    scales, logits, spectral = _inputs()
    output = adapter(scales, logits, spectral)
    assert output.boundary_logits.shape == (3,)
    parameter_names = {name for name, _ in adapter.named_parameters()}
    assert not any("class_embedding" in name or "semantic" in name for name in parameter_names)


def test_non_adapter_variant_and_nonfour_groups_are_rejected() -> None:
    with pytest.raises(ValueError, match="bv, bg, or be"):
        FamilyCompatibleMultiscaleAdapter(variant="s1", feature_dim=8, num_classes=22)
    with pytest.raises(ValueError, match="four reviewed groups"):
        FamilyCompatibleMultiscaleAdapter(
            variant="bg", feature_dim=8, num_classes=22, physical_group_count=5
        )
