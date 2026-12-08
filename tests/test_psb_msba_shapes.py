"""PSB-MSBA aligned-scale routing shape and gradient tests."""

from __future__ import annotations

import pytest
import torch

from physem.models import (
    ClassPairCurriculum,
    PairwiseSemanticMSBARouter,
)


def _router() -> PairwiseSemanticMSBARouter:
    torch.manual_seed(41001)
    return PairwiseSemanticMSBARouter(
        feature_dim=6,
        semantic_dim=5,
        waveband_pattern_dim=7,
        num_scales=3,
        hidden_dim=12,
        pair_mode="curriculum",
        curriculum=ClassPairCurriculum(start_epoch=2, end_epoch=6),
    )


def test_psb_msba_spatial_shapes_scale_normalization_and_gradients() -> None:
    router = _router().train()
    features = [
        torch.randn(2, 6, 4, 4, requires_grad=True) + float(scale)
        for scale in range(3)
    ]
    embeddings = torch.randn(4, 5, requires_grad=True)
    patterns = torch.rand(4, 7, requires_grad=True)
    logits = torch.tensor([[4.0, 3.0, 1.0, 0.0], [0.0, 2.0, 4.0, 3.0]])
    output = router(
        features,
        class_embeddings=embeddings,
        class_waveband_patterns=patterns,
        logits=logits,
        targets=torch.tensor([1, 3]),
        epoch=3,
    )
    assert output.fused_features.shape == (2, 6, 4, 4)
    assert output.scale_weights.shape == (2, 3)
    assert torch.allclose(output.scale_weights.sum(dim=-1), torch.ones(2))
    assert output.semantic_difference.shape == (2, 5)
    assert output.waveband_difference.shape == (2, 7)
    assert output.curriculum_ratio == 0.25
    output.fused_features.square().mean().backward()
    assert embeddings.grad is not None and embeddings.grad.abs().sum() > 0
    assert patterns.grad is not None and patterns.grad.abs().sum() > 0
    assert router.router[0].weight.grad is not None


def test_gt_hard_negative_can_be_restricted_to_confusable_classes() -> None:
    router = PairwiseSemanticMSBARouter(
        feature_dim=3,
        semantic_dim=2,
        waveband_pattern_dim=4,
        num_scales=2,
        pair_mode="gt_hard",
    ).train()
    confusable = torch.tensor(
        [
            [False, False, True, False],
            [False, False, False, True],
            [True, False, False, False],
            [False, True, False, False],
        ]
    )
    output = router(
        [torch.randn(2, 3), torch.randn(2, 3)],
        class_embeddings=torch.randn(4, 2),
        class_waveband_patterns=torch.rand(4, 4),
        logits=torch.tensor([[1.0, 9.0, 2.0, 8.0], [8.0, 1.0, 9.0, 2.0]]),
        targets=torch.tensor([0, 1]),
        confusable_mask=confusable,
    )
    assert output.ground_truth_negative_ids is not None
    assert output.ground_truth_negative_ids.tolist() == [2, 3]
    assert output.curriculum_ratio == 0.0


def test_router_rejects_unaligned_msba_features() -> None:
    router = _router()
    with pytest.raises(ValueError, match="already be aligned"):
        router(
            [torch.randn(2, 6, 4, 4), torch.randn(2, 6, 2, 2), torch.randn(2, 6, 4, 4)],
            class_embeddings=torch.randn(4, 5),
            class_waveband_patterns=torch.rand(4, 7),
            logits=torch.randn(2, 4),
            targets=torch.tensor([0, 1]),
            epoch=2,
        )
