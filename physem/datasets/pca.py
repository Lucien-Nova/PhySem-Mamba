"""Leakage-safe PCA fitted only from frozen supervised training centers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch.utils.data import Dataset

from physem.datasets.normalization import ndarray_sha256


@dataclass(frozen=True)
class TrainCenterPCA:
    """A deterministic PCA projection with explicit fitting provenance."""

    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    explained_variance: NDArray[np.float64]
    sample_count: int
    training_coordinates_sha256: str

    def transform(self, values: ArrayLike) -> NDArray[np.float32]:
        array = np.asarray(values)
        if array.shape[-1] != self.mean.size:
            raise ValueError("PCA input band count does not match fitted projection")
        if not np.isfinite(array).all():
            raise ValueError("PCA input contains NaN/Inf")
        result = (array.astype(np.float64, copy=False) - self.mean) @ self.components.T
        return result.astype(np.float32, copy=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "fit_scope": "frozen_k_shot_training_centers_only",
            "sample_count": self.sample_count,
            "input_bands": int(self.mean.size),
            "output_components": int(self.components.shape[0]),
            "training_coordinates_sha256": self.training_coordinates_sha256,
            "mean_sha256": ndarray_sha256(self.mean),
            "components_sha256": ndarray_sha256(self.components),
            "explained_variance": self.explained_variance.tolist(),
        }


def save_train_center_pca(
    path: str | Path,
    projection: TrainCenterPCA,
    *,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a deterministic train-center PCA with auditable provenance."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(provenance or {})
    payload["projection"] = projection.to_dict()
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            mean=projection.mean,
            components=projection.components,
            explained_variance=projection.explained_variance,
            sample_count=np.asarray(projection.sample_count, dtype=np.int64),
            training_coordinates_sha256=np.asarray(
                projection.training_coordinates_sha256
            ),
            provenance_json=np.asarray(
                json.dumps(payload, sort_keys=True, ensure_ascii=False)
            ),
        )
    temporary.replace(target)
    return target


def load_train_center_pca(
    path: str | Path,
) -> tuple[TrainCenterPCA, dict[str, Any]]:
    """Load a PCA artifact without permitting pickle-backed fields."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        required = {
            "mean",
            "components",
            "explained_variance",
            "sample_count",
            "training_coordinates_sha256",
            "provenance_json",
        }
        if set(payload.files) != required:
            raise ValueError("Train-center PCA artifact fields are incomplete")
        projection = TrainCenterPCA(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            components=np.asarray(payload["components"], dtype=np.float64),
            explained_variance=np.asarray(
                payload["explained_variance"], dtype=np.float64
            ),
            sample_count=int(np.asarray(payload["sample_count"]).item()),
            training_coordinates_sha256=str(
                np.asarray(payload["training_coordinates_sha256"]).item()
            ),
        )
        provenance = json.loads(str(np.asarray(payload["provenance_json"]).item()))
    if projection.mean.ndim != 1:
        raise ValueError("PCA mean must have shape [bands]")
    if (
        projection.components.ndim != 2
        or projection.components.shape[1] != projection.mean.size
    ):
        raise ValueError("PCA components must have shape [components, bands]")
    if projection.explained_variance.shape != (projection.components.shape[0],):
        raise ValueError("PCA explained variance must align with components")
    if projection.sample_count < projection.components.shape[0]:
        raise ValueError("PCA component count exceeds the fitting sample count")
    if not all(
        np.isfinite(values).all()
        for values in (
            projection.mean,
            projection.components,
            projection.explained_variance,
        )
    ):
        raise ValueError("PCA artifact contains NaN/Inf")
    if not isinstance(provenance, dict):
        raise TypeError("PCA provenance must be a JSON object")
    declared = provenance.get("projection")
    if declared != projection.to_dict():
        raise ValueError("PCA artifact arrays do not match declared provenance")
    return projection, provenance


def fit_train_center_pca(
    standardized_center_spectra: ArrayLike,
    training_coordinates: ArrayLike,
    *,
    n_components: int = 30,
) -> TrainCenterPCA:
    """Fit PCA from standardized spectra at K-shot training centers only."""
    spectra = np.asarray(standardized_center_spectra, dtype=np.float64)
    coordinates = np.asarray(training_coordinates, dtype=np.int64)
    if spectra.ndim != 2 or coordinates.shape != (spectra.shape[0], 2):
        raise ValueError("Spectra and coordinates must have shapes [N,B] and [N,2]")
    if not np.isfinite(spectra).all():
        raise ValueError("PCA fitting spectra contain NaN/Inf")
    if n_components < 1 or n_components > min(spectra.shape):
        raise ValueError("n_components exceeds the training-center PCA rank bound")
    mean = spectra.mean(axis=0)
    centered = spectra - mean
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    components = right_vectors[:n_components].copy()
    # Remove the arbitrary SVD sign so artifacts are stable across LAPACK builds.
    pivots = np.abs(components).argmax(axis=1)
    signs = np.sign(components[np.arange(n_components), pivots])
    components *= np.where(signs == 0.0, 1.0, signs)[:, None]
    variance = np.square(singular_values[:n_components]) / max(spectra.shape[0] - 1, 1)
    return TrainCenterPCA(
        mean=mean,
        components=components,
        explained_variance=variance,
        sample_count=int(spectra.shape[0]),
        training_coordinates_sha256=ndarray_sha256(coordinates),
    )


class PCATransformedPatchDataset(Dataset):
    """Apply one frozen spectral PCA to patches returned by another dataset."""

    def __init__(
        self,
        base: Dataset,
        projection: TrainCenterPCA,
        *,
        preproject_padded_cube: bool = False,
        projected_padded_cube: NDArray[np.float32] | None = None,
    ) -> None:
        if preproject_padded_cube and projected_padded_cube is not None:
            raise ValueError("provide either eager projection or a shared projection")
        self.base: Dataset | None = base
        self.projection = projection
        self._projected_padded_cube: NDArray[np.float32] | None = None
        self._coordinates: NDArray[np.int64] | None = None
        self._targets: NDArray[np.int64] | None = None
        self._patch_size: int | None = None
        if preproject_padded_cube or projected_padded_cube is not None:
            required = ("padded_cube", "coordinates", "targets", "patch_size")
            if not all(hasattr(base, name) for name in required):
                raise TypeError("eager PCA requires a padded coordinate patch dataset")
            padded = np.asarray(getattr(base, "padded_cube"))
            coordinates = np.asarray(getattr(base, "coordinates"), dtype=np.int64)
            targets = np.asarray(getattr(base, "targets"), dtype=np.int64)
            patch_size = int(getattr(base, "patch_size"))
            expected_shape = padded.shape[:2] + (projection.components.shape[0],)
            if projected_padded_cube is None:
                # Transform in row chunks to avoid a full float64 copy of a
                # large HSI cube.  This is mathematically identical to the
                # former per-patch transform, including transformed padding.
                projected = np.empty(expected_shape, dtype=np.float32)
                rows_per_chunk = max(1, 65536 // max(padded.shape[1], 1))
                for start in range(0, padded.shape[0], rows_per_chunk):
                    stop = min(start + rows_per_chunk, padded.shape[0])
                    projected[start:stop] = projection.transform(padded[start:stop])
            else:
                projected = np.asarray(projected_padded_cube)
                if projected.dtype != np.float32 or projected.shape != expected_shape:
                    raise ValueError("shared projected padded cube has wrong shape or dtype")
            self._projected_padded_cube = projected
            self._coordinates = coordinates
            self._targets = targets
            self._patch_size = patch_size
            # Coordinates/targets are copied above; dropping the base releases
            # its duplicate full standardized cube for P1 train/test views.
            self.base = None

    @property
    def projected_padded_cube(self) -> NDArray[np.float32] | None:
        return self._projected_padded_cube

    def __len__(self) -> int:
        if self._coordinates is not None:
            return int(self._coordinates.shape[0])
        if self.base is None:
            raise RuntimeError("PCA dataset base is unavailable")
        return len(self.base)

    def __getitem__(self, index: int):
        if self._projected_padded_cube is not None:
            if self._coordinates is None or self._targets is None or self._patch_size is None:
                raise RuntimeError("eager PCA dataset metadata is incomplete")
            row, column = (int(value) for value in self._coordinates[index])
            patch = self._projected_padded_cube[
                row : row + self._patch_size,
                column : column + self._patch_size,
                :,
            ]
            patch_bhw = np.ascontiguousarray(patch.transpose(2, 0, 1))
            return (
                torch.from_numpy(patch_bhw),
                torch.tensor(int(self._targets[index]), dtype=torch.long),
                torch.tensor((row, column), dtype=torch.long),
            )
        if self.base is None:
            raise RuntimeError("PCA dataset base is unavailable")
        patch, target, coordinate = self.base[index]
        if not isinstance(patch, torch.Tensor) or patch.ndim != 3:
            raise TypeError("PCA patch wrapper expects a [B,H,W] tensor")
        values = patch.numpy().transpose(1, 2, 0)
        projected = self.projection.transform(values).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(projected)), target, coordinate
