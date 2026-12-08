"""Version-pinned frozen text encoding and exact-text embedding caches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from physem.utils.hashing import stable_hash


@dataclass(frozen=True)
class FrozenTextEncoderSpec:
    """Reproducible Hugging Face encoder identity and pooling contract."""

    model_id: str
    revision: str
    pooling: str = "attention_mask_mean"
    normalize: bool = True
    max_length: int = 256

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty")
        if not self.revision.strip() or self.revision in {"main", "master"}:
            raise ValueError("revision must be an immutable commit, not a branch")
        if self.pooling != "attention_mask_mean":
            raise ValueError("Only attention_mask_mean pooling is supported")
        if self.max_length < 1:
            raise ValueError("max_length must be positive")


@dataclass(frozen=True)
class FrozenTextEmbeddingCache:
    """Loaded embeddings tied exactly to text order and encoder revision."""

    embeddings: torch.Tensor
    texts_sha256: str
    spec: FrozenTextEncoderSpec


@torch.no_grad()
def encode_frozen_texts(
    texts: Sequence[str],
    spec: FrozenTextEncoderSpec,
    *,
    device: str | torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Encode non-empty texts with a frozen revision-pinned Transformer."""
    normalized_texts = _validate_texts(texts)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        trust_remote_code=False,
    )
    model = AutoModel.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        trust_remote_code=False,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    encoded_parts: list[torch.Tensor] = []
    for start in range(0, len(normalized_texts), batch_size):
        batch = tokenizer(
            normalized_texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=spec.max_length,
            return_tensors="pt",
        )
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        if spec.normalize:
            pooled = F.normalize(pooled, dim=-1)
        encoded_parts.append(pooled.float().cpu())
    embeddings = torch.cat(encoded_parts, dim=0)
    if not torch.isfinite(embeddings).all():
        raise FloatingPointError("Frozen text encoder produced NaN or Inf")
    return embeddings


def save_frozen_text_embedding_cache(
    path: str | Path,
    texts: Sequence[str],
    embeddings: torch.Tensor,
    spec: FrozenTextEncoderSpec,
) -> Path:
    """Save an embedding matrix with exact text and model provenance."""
    normalized_texts = _validate_texts(texts)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(normalized_texts):
        raise ValueError("embeddings must have shape [len(texts), dimension]")
    if not torch.is_floating_point(embeddings) or not torch.isfinite(embeddings).all():
        raise ValueError("embeddings must be finite floating point")
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        embeddings=embeddings.detach().cpu().float().numpy(),
        texts_sha256=np.asarray(stable_hash(list(normalized_texts))),
        model_id=np.asarray(spec.model_id),
        revision=np.asarray(spec.revision),
        pooling=np.asarray(spec.pooling),
        normalize=np.asarray(spec.normalize, dtype=np.bool_),
        max_length=np.asarray(spec.max_length, dtype=np.int64),
    )
    return output


def load_frozen_text_embedding_cache(
    path: str | Path,
    texts: Sequence[str],
    expected_spec: FrozenTextEncoderSpec,
) -> FrozenTextEmbeddingCache:
    """Load a cache only when texts, order, encoder, and pooling all match."""
    normalized_texts = _validate_texts(texts)
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {
            "embeddings",
            "texts_sha256",
            "model_id",
            "revision",
            "pooling",
            "normalize",
            "max_length",
        }
        if set(payload.files) != required:
            raise ValueError("Frozen text embedding cache fields differ from schema")
        embeddings = np.asarray(payload["embeddings"])
        texts_sha256 = str(payload["texts_sha256"])
        observed_spec = FrozenTextEncoderSpec(
            model_id=str(payload["model_id"]),
            revision=str(payload["revision"]),
            pooling=str(payload["pooling"]),
            normalize=bool(payload["normalize"]),
            max_length=int(payload["max_length"]),
        )
    expected_hash = stable_hash(list(normalized_texts))
    if texts_sha256 != expected_hash:
        raise ValueError("Frozen text cache does not match exact text content/order")
    if observed_spec != expected_spec:
        raise ValueError("Frozen text cache encoder specification differs")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(normalized_texts):
        raise ValueError("Frozen text cache embedding shape differs")
    if embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError("Frozen text cache must contain finite float32 embeddings")
    return FrozenTextEmbeddingCache(
        embeddings=torch.from_numpy(embeddings.copy()),
        texts_sha256=texts_sha256,
        spec=observed_spec,
    )


def _validate_texts(texts: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(text.strip() for text in texts)
    if not normalized or any(not text for text in normalized):
        raise ValueError("texts must contain non-empty strings")
    return normalized
