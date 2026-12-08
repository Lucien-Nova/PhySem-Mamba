"""Lazy hyperspectral patch extraction without whole-scene materialization."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch.utils.data import Dataset

from physem.datasets.normalization import TrainOnlyStandardizer


class HyperspectralPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Extract normalized `[B, P, P]` patches at frozen center coordinates."""

    def __init__(
        self,
        cube: ArrayLike,
        labels: ArrayLike,
        coordinates: ArrayLike,
        *,
        patch_size: int,
        standardizer: TrainOnlyStandardizer,
    ) -> None:
        self.cube = np.asarray(cube)
        self.labels = np.asarray(labels)
        self.coordinates = np.asarray(coordinates, dtype=np.int64)
        self.patch_size = patch_size
        self.standardizer = standardizer
        if self.cube.ndim != 3:
            raise ValueError(f"Cube must be [H, W, B], received {self.cube.shape}")
        if self.labels.shape != self.cube.shape[:2]:
            raise ValueError("Label map must match the cube's spatial shape")
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise TypeError("Labels must use an integer dtype")
        if self.coordinates.ndim != 2 or self.coordinates.shape[1:] != (2,):
            raise ValueError("coordinates must have shape [N, 2]")
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd integer")
        if self.standardizer.mean.size != self.cube.shape[-1]:
            raise ValueError("Standardizer band count does not match the cube")
        radius = patch_size // 2
        if self.coordinates.size:
            rows = self.coordinates[:, 0]
            columns = self.coordinates[:, 1]
            if (
                np.any(rows < radius)
                or np.any(rows >= self.cube.shape[0] - radius)
                or np.any(columns < radius)
                or np.any(columns >= self.cube.shape[1] - radius)
            ):
                raise ValueError("At least one coordinate cannot support a full patch")
            if np.any(self.labels[rows, columns] <= 0):
                raise ValueError("Every patch center must have a foreground label")

    def __len__(self) -> int:
        """Return the number of frozen patch centers."""
        return int(self.coordinates.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized patch, zero-based class target, and center coordinate."""
        row, column = (int(value) for value in self.coordinates[index])
        radius = self.patch_size // 2
        patch_hwb = self.cube[
            row - radius : row + radius + 1,
            column - radius : column + radius + 1,
            :,
        ]
        normalized = self.standardizer.transform(patch_hwb)
        patch_bhw = np.ascontiguousarray(normalized.transpose(2, 0, 1))
        target = int(self.labels[row, column]) - 1
        return (
            torch.from_numpy(patch_bhw),
            torch.tensor(target, dtype=torch.long),
            torch.tensor((row, column), dtype=torch.long),
        )

    def __getstate__(self) -> dict[str, Any]:
        """Return normal instance state for explicit DataLoader pickling."""
        return self.__dict__.copy()


def mask_coordinates(mask: ArrayLike) -> NDArray[np.int64]:
    """Return row-major `[N, 2]` coordinates from a boolean center mask."""
    array = np.asarray(mask)
    if array.ndim != 2 or array.dtype != np.bool_:
        raise TypeError("mask must be a two-dimensional boolean array")
    return np.argwhere(array).astype(np.int64, copy=False)
