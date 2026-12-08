"""Auditable semantic-knowledge records and sensor routing."""

from physem.knowledge.schema import (
    ClassKnowledge,
    KnowledgeAudit,
    KnowledgeSource,
    KnowledgeValidationError,
    SpectralAttribute,
    audit_knowledge_base,
    build_confusable_class_mask,
    load_class_knowledge,
    load_knowledge_sources,
)
from physem.knowledge.sensor_mask import (
    SensorValidityMask,
    build_sensor_validity_mask,
)
from physem.knowledge.tensors import (
    RESPONSE_TYPE_TO_ID,
    StructuredKnowledgeTensors,
    knowledge_text_sequences,
    tensorize_reviewed_knowledge,
)
from physem.knowledge.text_embeddings import (
    FrozenTextEmbeddingCache,
    FrozenTextEncoderSpec,
    encode_frozen_texts,
    load_frozen_text_embedding_cache,
    save_frozen_text_embedding_cache,
)
from physem.knowledge.honghu_family import (
    honghu_family_text_sequences,
    swap_honghu_physical_groups,
    tensorize_honghu_family_knowledge,
)

__all__ = [
    "ClassKnowledge",
    "KnowledgeAudit",
    "KnowledgeSource",
    "KnowledgeValidationError",
    "RESPONSE_TYPE_TO_ID",
    "FrozenTextEmbeddingCache",
    "FrozenTextEncoderSpec",
    "SensorValidityMask",
    "SpectralAttribute",
    "StructuredKnowledgeTensors",
    "knowledge_text_sequences",
    "audit_knowledge_base",
    "build_confusable_class_mask",
    "build_sensor_validity_mask",
    "load_class_knowledge",
    "load_frozen_text_embedding_cache",
    "load_knowledge_sources",
    "tensorize_reviewed_knowledge",
    "honghu_family_text_sequences",
    "swap_honghu_physical_groups",
    "tensorize_honghu_family_knowledge",
    "encode_frozen_texts",
    "save_frozen_text_embedding_cache",
]
