"""Physics-grounded training losses."""

from physem.losses.boundary import class_boundary_mask, masked_cross_entropy
from physem.losses.evidence import (
    EvidenceConsistencyOutput,
    EvidencePriorOutput,
    aggregate_attribute_evidence_prior,
    spectral_evidence_consistency_loss,
)
from physem.losses.parallel_objective import (
    ParallelPhySemLossOutput,
    PhySemLossWeights,
    parallel_physem_loss,
)

__all__ = [
    "EvidenceConsistencyOutput",
    "EvidencePriorOutput",
    "aggregate_attribute_evidence_prior",
    "spectral_evidence_consistency_loss",
    "class_boundary_mask",
    "masked_cross_entropy",
    "ParallelPhySemLossOutput",
    "PhySemLossWeights",
    "parallel_physem_loss",
]
