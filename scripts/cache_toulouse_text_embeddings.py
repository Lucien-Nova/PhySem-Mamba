#!/usr/bin/env python3
"""Cache revision-pinned frozen text embeddings for Toulouse knowledge."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

from physem.knowledge import (
    FrozenTextEncoderSpec,
    audit_knowledge_base,
    encode_frozen_texts,
    knowledge_text_sequences,
    load_class_knowledge,
    load_frozen_text_embedding_cache,
    load_knowledge_sources,
    save_frozen_text_embedding_cache,
)
from physem.utils.hashing import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "knowledge" / "toulouse.yaml"


def main() -> None:
    """Encode exact texts under either strict draft or reviewed mode."""
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    scientific_use = config.get("scientific_use_enabled") is True
    classes_path = PROJECT_ROOT / config["classes"]
    sources_path = PROJECT_ROOT / config["sources"]
    classes = load_class_knowledge(classes_path)
    sources = load_knowledge_sources(sources_path)
    audit = audit_knowledge_base(
        classes,
        sources,
        require_stage4a_complete=scientific_use,
    )
    if scientific_use and audit.reviewed_class_count != audit.class_count:
        raise ValueError("Scientific embedding cache requires all classes reviewed")
    if not scientific_use and audit.reviewed_class_count != 0:
        raise ValueError("Draft cache mode requires every class to remain draft")
    class_texts, attribute_texts = knowledge_text_sequences(classes)
    encoder = config["text_encoder"]
    spec = FrozenTextEncoderSpec(
        model_id=encoder["model_id"],
        revision=encoder["revision"],
        pooling=encoder["pooling"],
        normalize=bool(encoder["normalize"]),
        max_length=int(encoder["max_length"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_embeddings = encode_frozen_texts(
        class_texts, spec, device=device, batch_size=32
    )
    attribute_embeddings = encode_frozen_texts(
        attribute_texts, spec, device=device, batch_size=32
    )
    if class_embeddings.shape[1] != int(encoder["dimension"]):
        raise ValueError("Configured text encoder dimension differs from output")
    cache = config["embedding_cache"]
    class_path = save_frozen_text_embedding_cache(
        PROJECT_ROOT / cache["class"], class_texts, class_embeddings, spec
    )
    attribute_path = save_frozen_text_embedding_cache(
        PROJECT_ROOT / cache["attribute"],
        attribute_texts,
        attribute_embeddings,
        spec,
    )
    loaded_class = load_frozen_text_embedding_cache(class_path, class_texts, spec)
    loaded_attribute = load_frozen_text_embedding_cache(
        attribute_path, attribute_texts, spec
    )
    report = {
        "status": "passed_reviewed_cache" if scientific_use else "passed_draft_cache_only",
        "dataset": "toulouse",
        "scientific_use_enabled": scientific_use,
        "reviewed_class_count": audit.reviewed_class_count,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "pooling": spec.pooling,
        "normalized": spec.normalize,
        "device": str(device),
        "class_embedding_shape": list(loaded_class.embeddings.shape),
        "attribute_embedding_shape": list(loaded_attribute.embeddings.shape),
        "class_texts_sha256": loaded_class.texts_sha256,
        "attribute_texts_sha256": loaded_attribute.texts_sha256,
        "class_cache": str(class_path.relative_to(PROJECT_ROOT)),
        "class_cache_sha256": sha256_file(class_path),
        "attribute_cache": str(attribute_path.relative_to(PROJECT_ROOT)),
        "attribute_cache_sha256": sha256_file(attribute_path),
        "config_sha256": sha256_file(CONFIG_PATH),
    }
    report_path = PROJECT_ROOT / config["report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
