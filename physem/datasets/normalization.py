"""Auditable standardization fitted exclusively on training-region pixels."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


def ndarray_sha256(array: ArrayLike) -> str:
    """Hash array dtype, shape, and C-order bytes without ambiguous coercions."""
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class TrainOnlyStandardizer:
    """Per-band population statistics with training-mask provenance."""

    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    sample_count: int
    constant_band_indices: tuple[int, ...]
    training_mask_sha256: str

    def transform(self, values: ArrayLike) -> NDArray[np.float32]:
        """Standardize an array whose final dimension is the spectral axis."""
        array = np.asarray(values)
        if array.ndim < 1 or array.shape[-1] != self.mean.size:
            raise ValueError(
                f"Expected final dimension {self.mean.size}, received {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError("Cannot standardize values containing NaN/Inf")
        normalized = (array.astype(np.float64, copy=False) - self.mean) / self.scale
        return normalized.astype(np.float32, copy=False)

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible provenance and numerical statistics."""
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "sample_count": self.sample_count,
            "constant_band_indices": list(self.constant_band_indices),
            "training_mask_sha256": self.training_mask_sha256,
        }


def fit_train_only_standardizer(
    cube: ArrayLike,
    training_mask: ArrayLike,
    *,
    chunk_size: int = 65_536,
    constant_tolerance: float = 1e-12,
) -> TrainOnlyStandardizer:
    """Fit stable per-band mean/std using only coordinates selected by the mask."""
    cube_array = np.asarray(cube)
    mask = np.asarray(training_mask)
    if cube_array.ndim != 3:
        raise ValueError(f"Cube must be [H, W, B], received {cube_array.shape}")
    if mask.shape != cube_array.shape[:2]:
        raise ValueError(
            f"Training mask shape {mask.shape} does not match {cube_array.shape[:2]}"
        )
    if mask.dtype != np.bool_:
        raise TypeError("Training mask must have boolean dtype")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if constant_tolerance < 0.0 or not np.isfinite(constant_tolerance):
        raise ValueError("constant_tolerance must be finite and non-negative")
    rows, columns = np.nonzero(mask)
    sample_count = int(rows.size)
    if sample_count < 2:
        raise ValueError("At least two training-region pixels are required")

    bands = cube_array.shape[-1]
    mean = np.zeros(bands, dtype=np.float64)
    second_moment = np.zeros(bands, dtype=np.float64)
    merged_count = 0
    for start in range(0, sample_count, chunk_size):
        stop = min(start + chunk_size, sample_count)
        selected = np.asarray(
            cube_array[rows[start:stop], columns[start:stop], :],
            dtype=np.float64,
        )
        if not np.isfinite(selected).all():
            raise ValueError("Training region contains NaN/Inf")
        chunk_count = selected.shape[0]
        chunk_mean = selected.mean(axis=0)
        chunk_second_moment = np.square(selected - chunk_mean).sum(axis=0)
        if merged_count == 0:
            mean = chunk_mean
            second_moment = chunk_second_moment
            merged_count = chunk_count
            continue
        delta = chunk_mean - mean
        combined_count = merged_count + chunk_count
        second_moment += (
            chunk_second_moment
            + np.square(delta) * merged_count * chunk_count / combined_count
        )
        mean += delta * chunk_count / combined_count
        merged_count = combined_count

    variance = np.maximum(second_moment / sample_count, 0.0)
    raw_scale = np.sqrt(variance)
    constant = np.flatnonzero(raw_scale <= constant_tolerance)
    scale = raw_scale.copy()
    scale[constant] = 1.0
    return TrainOnlyStandardizer(
        mean=mean,
        scale=scale,
        sample_count=sample_count,
        constant_band_indices=tuple(int(index) for index in constant),
        training_mask_sha256=ndarray_sha256(mask),
    )


def save_standardizer(
    standardizer: TrainOnlyStandardizer,
    path: str | Path,
) -> Path:
    """Persist standardizer arrays and provenance in a non-pickle NPZ."""
    output_path = Path(path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        mean=standardizer.mean,
        scale=standardizer.scale,
        sample_count=np.asarray(standardizer.sample_count, dtype=np.int64),
        constant_band_indices=np.asarray(
            standardizer.constant_band_indices, dtype=np.int64
        ),
        training_mask_sha256=np.asarray(standardizer.training_mask_sha256),
    )
    return output_path


def load_standardizer(path: str | Path) -> TrainOnlyStandardizer:
    """Load a standardizer saved by :func:`save_standardizer` without pickle."""
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Standardizer not found: {input_path}")
    with np.load(input_path, allow_pickle=False) as payload:
        return TrainOnlyStandardizer(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            sample_count=int(payload["sample_count"]),
            constant_band_indices=tuple(
                int(value) for value in payload["constant_band_indices"]
            ),
            training_mask_sha256=str(payload["training_mask_sha256"]),
        )
