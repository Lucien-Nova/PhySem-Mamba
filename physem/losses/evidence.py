"""Sensor-masked evidence priors and Jensen-Shannon consistency loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class EvidencePriorOutput:
    """Normalized band prior and samples with at least one usable attribute."""

    prior: torch.Tensor
    valid_samples: torch.Tensor


@dataclass(frozen=True)
class EvidenceConsistencyOutput:
    """Reduced SECL value plus distributions needed for copying audits."""

    loss: torch.Tensor
    per_sample: torch.Tensor
    valid_samples: torch.Tensor
    predicted_distribution: torch.Tensor
    prior_distribution: torch.Tensor


def aggregate_attribute_evidence_prior(
    support: torch.Tensor,
    valid_attributes: torch.Tensor,
    *,
    attribute_confidence: torch.Tensor | None = None,
) -> EvidencePriorOutput:
    """Aggregate valid attribute support into a normalized band distribution.

    Invalid attributes are multiplied out before aggregation. Samples without
    positive valid support receive an exact all-zero prior and a false validity
    flag; downstream SECL excludes them rather than inventing a uniform prior.
    """
    support_batched = _as_batched_support(support)
    batch_size, attributes, _ = support_batched.shape
    valid = _as_batched_validity(
        valid_attributes,
        batch_size=batch_size,
        attributes=attributes,
        device=support_batched.device,
    )
    if not torch.isfinite(support_batched).all():
        raise ValueError("support contains NaN or Inf")
    if (support_batched < 0).any() or (support_batched > 1).any():
        raise ValueError("support values must lie in [0, 1]")
    confidence = _as_batched_confidence(
        attribute_confidence,
        valid=valid,
        dtype=support_batched.dtype,
        device=support_batched.device,
    )
    weights = confidence * valid.to(dtype=support_batched.dtype)
    unnormalized = torch.einsum("nk,nkb->nb", weights, support_batched)
    mass = unnormalized.sum(dim=-1, keepdim=True)
    valid_samples = mass.squeeze(-1) > 0
    prior = torch.where(
        valid_samples.unsqueeze(-1),
        unnormalized / mass.clamp_min(torch.finfo(unnormalized.dtype).tiny),
        torch.zeros_like(unnormalized),
    )
    return EvidencePriorOutput(prior=prior, valid_samples=valid_samples)


def spectral_evidence_consistency_loss(
    predicted_logits: torch.Tensor,
    target_prior: torch.Tensor,
    *,
    band_mask: torch.Tensor | None = None,
    sample_mask: torch.Tensor | None = None,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> EvidenceConsistencyOutput:
    """Compute ``D_JS(q || p)`` without a prior or wavelength fallback.

    ``predicted_logits`` defines data-derived evidence ``q``. ``target_prior``
    is a non-negative band prior assembled from source-audited attributes.
    Rows with no positive prior mass are marked invalid and contribute exactly
    zero. ``band_mask`` can remove unavailable sensor bands before both
    distributions are normalized.
    """
    if predicted_logits.ndim != 2:
        raise ValueError("predicted_logits must have shape [batch, bands]")
    if predicted_logits.shape[0] < 1 or predicted_logits.shape[1] < 1:
        raise ValueError("predicted_logits must contain samples and bands")
    if target_prior.shape != predicted_logits.shape:
        raise ValueError("target_prior must match predicted_logits")
    if not torch.is_floating_point(predicted_logits):
        raise TypeError("predicted_logits must be floating point")
    prior = target_prior.to(
        device=predicted_logits.device, dtype=predicted_logits.dtype
    )
    if not torch.isfinite(predicted_logits).all():
        raise ValueError("predicted_logits contains NaN or Inf")
    if not torch.isfinite(prior).all() or (prior < 0).any():
        raise ValueError("target_prior must be finite and non-negative")

    mask = _as_band_mask(band_mask, predicted_logits)
    available_bands = mask.any(dim=-1)
    safe_mask = mask.clone()
    safe_mask[~available_bands, 0] = True
    masked_logits = predicted_logits.masked_fill(~safe_mask, -torch.inf)
    predicted = torch.softmax(masked_logits, dim=-1)
    predicted = predicted * mask.to(dtype=predicted.dtype)
    predicted_mass = predicted.sum(dim=-1, keepdim=True)
    predicted = torch.where(
        available_bands.unsqueeze(-1),
        predicted / predicted_mass.clamp_min(torch.finfo(predicted.dtype).tiny),
        torch.zeros_like(predicted),
    )

    masked_prior = prior * mask.to(dtype=prior.dtype)
    prior_mass = masked_prior.sum(dim=-1, keepdim=True)
    valid_samples = available_bands & (prior_mass.squeeze(-1) > 0)
    if sample_mask is not None:
        if sample_mask.dtype != torch.bool or sample_mask.shape != valid_samples.shape:
            raise ValueError("sample_mask must be boolean with shape [batch]")
        valid_samples = valid_samples & sample_mask.to(device=valid_samples.device)
    normalized_prior = torch.where(
        valid_samples.unsqueeze(-1),
        masked_prior / prior_mass.clamp_min(torch.finfo(prior.dtype).tiny),
        torch.zeros_like(masked_prior),
    )
    predicted = predicted * valid_samples.unsqueeze(-1).to(predicted.dtype)

    midpoint = 0.5 * (predicted + normalized_prior)
    tiny = torch.finfo(predicted.dtype).tiny
    kl_predicted = predicted * (
        torch.log(predicted.clamp_min(tiny)) - torch.log(midpoint.clamp_min(tiny))
    )
    kl_prior = normalized_prior * (
        torch.log(normalized_prior.clamp_min(tiny))
        - torch.log(midpoint.clamp_min(tiny))
    )
    per_sample = 0.5 * (kl_predicted + kl_prior).sum(dim=-1)
    per_sample = per_sample * valid_samples.to(dtype=per_sample.dtype)
    if reduction == "none":
        loss = per_sample
    elif reduction == "sum":
        loss = per_sample.sum()
    elif reduction == "mean":
        denominator = valid_samples.sum().clamp_min(1).to(per_sample.dtype)
        loss = per_sample.sum() / denominator
    else:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    return EvidenceConsistencyOutput(
        loss=loss,
        per_sample=per_sample,
        valid_samples=valid_samples,
        predicted_distribution=predicted,
        prior_distribution=normalized_prior,
    )


def _as_batched_support(support: torch.Tensor) -> torch.Tensor:
    if support.ndim == 2:
        support = support.unsqueeze(0)
    elif support.ndim != 3:
        raise ValueError("support must have shape [attributes, bands] or [batch, attributes, bands]")
    if not torch.is_floating_point(support):
        support = support.float()
    return support


def _as_batched_validity(
    valid: torch.Tensor,
    *,
    batch_size: int,
    attributes: int,
    device: torch.device,
) -> torch.Tensor:
    if valid.dtype != torch.bool:
        raise TypeError("valid_attributes must be boolean")
    if valid.ndim == 1 and valid.shape == (attributes,):
        valid = valid.unsqueeze(0).expand(batch_size, -1)
    elif valid.ndim != 2 or valid.shape != (batch_size, attributes):
        raise ValueError("valid_attributes shape does not match support")
    return valid.to(device=device)


def _as_batched_confidence(
    confidence: torch.Tensor | None,
    *,
    valid: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if confidence is None:
        return torch.ones(valid.shape, dtype=dtype, device=device)
    if confidence.ndim == 1 and confidence.shape == (valid.shape[1],):
        confidence = confidence.unsqueeze(0).expand(valid.shape[0], -1)
    elif confidence.ndim != 2 or confidence.shape != valid.shape:
        raise ValueError("attribute_confidence shape does not match valid_attributes")
    confidence = confidence.to(device=device, dtype=dtype)
    if not torch.isfinite(confidence).all():
        raise ValueError("attribute_confidence contains NaN or Inf")
    if (confidence < 0).any() or (confidence > 1).any():
        raise ValueError("attribute_confidence must lie in [0, 1]")
    return confidence


def _as_band_mask(mask: torch.Tensor | None, reference: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(reference, dtype=torch.bool)
    if mask.dtype != torch.bool:
        raise TypeError("band_mask must be boolean")
    if mask.ndim == 1 and mask.shape == (reference.shape[1],):
        mask = mask.unsqueeze(0).expand(reference.shape[0], -1)
    elif mask.shape != reference.shape:
        raise ValueError("band_mask must have shape [bands] or [batch, bands]")
    return mask.to(device=reference.device)
