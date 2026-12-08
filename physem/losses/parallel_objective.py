"""Joint objective for the integrated parallel PhySem-CenterMamba model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from physem.losses.evidence import spectral_evidence_consistency_loss
from physem.models.parallel_model import ParallelPhySemOutput


@dataclass(frozen=True)
class PhySemLossWeights:
    """Explicit weights for every execution-plan objective term."""

    classification: float = 1.0
    attribute: float = 0.2
    evidence: float = 0.05
    margin: float = 0.05
    boundary: float = 0.2
    prototype: float = 0.1

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"Loss weight {name} must be non-negative")


@dataclass(frozen=True)
class ParallelPhySemLossOutput:
    """Total loss, individual terms, and evidence validity counts."""

    loss: torch.Tensor
    classification: torch.Tensor
    attribute: torch.Tensor
    evidence: torch.Tensor
    margin: torch.Tensor
    boundary: torch.Tensor
    prototype: torch.Tensor
    valid_evidence_samples: int
    valid_margin_samples: int
    valid_attribute_pairs: int
    boundary_samples: int


def parallel_physem_loss(
    output: ParallelPhySemOutput,
    targets: torch.Tensor,
    *,
    weights: PhySemLossWeights = PhySemLossWeights(),
    boundary_mask: torch.Tensor | None = None,
    margin_value: float = 0.1,
    distinct_evidence_negatives: bool = False,
) -> ParallelPhySemLossOutput:
    """Compute the complete low-weight physics and boundary objective.

    Samples/classes without sensor-visible evidence are excluded from their
    physical term. They never receive a uniform or fabricated wavelength prior.
    """
    _validate_targets(targets, output.logits)
    if margin_value < 0:
        raise ValueError("margin_value must be non-negative")
    physical_requested = any(
        value > 0
        for value in (
            weights.attribute,
            weights.evidence,
            weights.margin,
            weights.prototype,
        )
    )
    if physical_requested and output.knowledge is None:
        raise ValueError("Physical loss weights require structured knowledge")
    if weights.boundary > 0 and boundary_mask is None:
        raise ValueError("A positive boundary weight requires boundary_mask")

    zero = output.logits.sum() * 0.0
    classification = F.cross_entropy(output.logits, targets.long())
    attribute_loss = zero
    evidence_loss = zero
    margin_loss = zero
    prototype_loss = zero
    valid_evidence_samples = 0
    valid_margin_samples = 0
    valid_attribute_pairs = 0

    if output.knowledge is not None:
        knowledge = output.knowledge
        target_prior = knowledge.class_waveband_patterns[targets.long()]
        evidence_output = spectral_evidence_consistency_loss(
            output.spectral.evidence_logits,
            target_prior,
        )
        evidence_loss = evidence_output.loss
        valid_evidence_samples = int(evidence_output.valid_samples.sum().item())
        attribute_loss, valid_attribute_pairs = _attribute_alignment_loss(
            output, targets
        )
        margin_loss, valid_margin_samples = _hard_negative_evidence_margin(
            output,
            targets,
            margin_value=margin_value,
            require_distinct_pattern=distinct_evidence_negatives,
        )
        if output.semantic_logits is None:
            raise RuntimeError("Knowledge-conditioned output lacks semantic logits")
        prototype_loss = F.cross_entropy(output.semantic_logits, targets.long())

    boundary_loss, boundary_samples = _sample_boundary_loss(
        output,
        targets,
        boundary_mask,
    )
    total = (
        weights.classification * classification
        + weights.attribute * attribute_loss
        + weights.evidence * evidence_loss
        + weights.margin * margin_loss
        + weights.boundary * boundary_loss
        + weights.prototype * prototype_loss
    )
    if not torch.isfinite(total):
        raise FloatingPointError("Parallel PhySem objective is non-finite")
    return ParallelPhySemLossOutput(
        loss=total,
        classification=classification,
        attribute=attribute_loss,
        evidence=evidence_loss,
        margin=margin_loss,
        boundary=boundary_loss,
        prototype=prototype_loss,
        valid_evidence_samples=valid_evidence_samples,
        valid_margin_samples=valid_margin_samples,
        valid_attribute_pairs=valid_attribute_pairs,
        boundary_samples=boundary_samples,
    )


def _attribute_alignment_loss(
    output: ParallelPhySemOutput,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    knowledge = output.knowledge
    if knowledge is None:
        return output.logits.sum() * 0.0, 0
    support = output.spectral.support
    valid = output.spectral.valid_attributes
    class_match = knowledge.attribute_class_ids.unsqueeze(0) == targets.unsqueeze(1)
    selected = valid & class_match
    support_mass = support.sum(dim=-1, keepdim=True)
    normalized_support = torch.where(
        support_mass > 0,
        support / support_mass.clamp_min(torch.finfo(support.dtype).tiny),
        torch.zeros_like(support),
    )
    band_features = torch.einsum(
        "nkb,nbd->nkd", normalized_support, output.spectral.tokens
    )
    attribute_tokens = knowledge.attribute_tokens.unsqueeze(0).expand_as(band_features)
    distances = 1.0 - F.cosine_similarity(band_features, attribute_tokens, dim=-1)
    pair_weights = (
        knowledge.attribute_confidence.unsqueeze(0)
        * selected.to(distances.dtype)
    )
    denominator = pair_weights.sum()
    if denominator <= 0:
        return distances.sum() * 0.0, 0
    loss = (distances * pair_weights).sum() / denominator
    return loss, int(selected.sum().item())


def _hard_negative_evidence_margin(
    output: ParallelPhySemOutput,
    targets: torch.Tensor,
    *,
    margin_value: float,
    require_distinct_pattern: bool = False,
) -> tuple[torch.Tensor, int]:
    knowledge = output.knowledge
    if knowledge is None:
        return output.logits.sum() * 0.0, 0
    if require_distinct_pattern:
        patterns = F.normalize(knowledge.class_waveband_patterns, dim=-1)
        similarity = patterns[targets.long()] @ patterns.transpose(0, 1)
        allowed = similarity < 0.95
    else:
        allowed = knowledge.confusable_mask[targets.long()].clone()
    allowed.scatter_(1, targets.long().unsqueeze(-1), False)
    if not allowed.any(dim=-1).all():
        raise ValueError("Every target requires an audited confusable class")
    negative_ids = output.preliminary_logits.masked_fill(
        ~allowed, -torch.inf
    ).argmax(dim=-1)
    positive_prior = knowledge.class_waveband_patterns[targets.long()]
    negative_prior = knowledge.class_waveband_patterns[negative_ids]
    positive = spectral_evidence_consistency_loss(
        output.spectral.evidence_logits,
        positive_prior,
        reduction="none",
    )
    negative = spectral_evidence_consistency_loss(
        output.spectral.evidence_logits,
        negative_prior,
        reduction="none",
    )
    valid = positive.valid_samples & negative.valid_samples
    per_sample = F.relu(margin_value + positive.per_sample - negative.per_sample)
    if not valid.any():
        return per_sample.sum() * 0.0, 0
    loss = per_sample[valid].mean()
    return loss, int(valid.sum().item())


def _sample_boundary_loss(
    output: ParallelPhySemOutput,
    targets: torch.Tensor,
    boundary_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, int]:
    logits = output.logits
    if boundary_mask is None:
        return logits.sum() * 0.0, 0
    if boundary_mask.dtype != torch.bool or boundary_mask.shape != targets.shape:
        raise ValueError("boundary_mask must be boolean with shape [batch]")
    mask = boundary_mask.to(device=logits.device)
    if output.psb_msba is not None and output.psb_msba.boundary_logits is not None:
        boundary_logits = output.psb_msba.boundary_logits
        if boundary_logits.shape != targets.shape:
            raise ValueError("boundary logits must align with targets")
        return (
            F.binary_cross_entropy_with_logits(
                boundary_logits,
                mask.to(dtype=boundary_logits.dtype),
            ),
            int(mask.sum().item()),
        )
    count = int(mask.sum().item())
    if count == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(logits[mask], targets.long()[mask]), count


def _validate_targets(targets: torch.Tensor, logits: torch.Tensor) -> None:
    if targets.shape != (logits.shape[0],):
        raise ValueError("targets must have shape [batch]")
    if targets.dtype == torch.bool or torch.is_floating_point(targets):
        raise TypeError("targets must contain integer class IDs")
    if targets.device != logits.device:
        raise ValueError("targets and logits must share a device")
    if (targets < 0).any() or (targets >= logits.shape[1]).any():
        raise ValueError("targets contains out-of-range class IDs")
