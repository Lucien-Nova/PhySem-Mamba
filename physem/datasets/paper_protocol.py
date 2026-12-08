"""Explicit random-pixel protocol used for CenterMamba paper calibration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch
from torch.utils.data import Dataset

from physem.datasets.normalization import TrainOnlyStandardizer, ndarray_sha256


@dataclass(frozen=True)
class PaperRandomPixelSplit:
    """One frozen random-pixel split, intentionally without spatial isolation."""

    train_coordinates: NDArray[np.int64]
    test_coordinates: NDArray[np.int64]
    train_targets: NDArray[np.int64]
    test_targets: NDArray[np.int64]
    seed: int
    samples_per_class: int
    rare_class_samples: int
    split_sha256: str

    @property
    def train_count(self) -> int:
        return int(self.train_coordinates.shape[0])

    @property
    def test_count(self) -> int:
        return int(self.test_coordinates.shape[0])


def create_paper_random_pixel_split(
    labels: ArrayLike,
    *,
    seed: int,
    samples_per_class: int = 50,
    rare_class_samples: int = 15,
) -> PaperRandomPixelSplit:
    """Select 50/class, or 15 when a class contains fewer than 50 pixels."""
    label_map = np.asarray(labels)
    if label_map.ndim != 2 or not np.issubdtype(label_map.dtype, np.integer):
        raise TypeError("labels must be a two-dimensional integer array")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if samples_per_class < 1 or rare_class_samples < 1:
        raise ValueError("sample counts must be positive")
    class_ids = np.unique(label_map[label_map > 0])
    if class_ids.size < 2 or not np.array_equal(
        class_ids, np.arange(1, int(class_ids.max()) + 1)
    ):
        raise ValueError("foreground labels must contain contiguous IDs starting at 1")

    generator = np.random.default_rng(seed)
    train_parts: list[NDArray[np.int64]] = []
    test_parts: list[NDArray[np.int64]] = []
    train_target_parts: list[NDArray[np.int64]] = []
    test_target_parts: list[NDArray[np.int64]] = []
    for class_id in class_ids:
        coordinates = np.argwhere(label_map == class_id).astype(np.int64, copy=False)
        requested = (
            rare_class_samples
            if coordinates.shape[0] < samples_per_class
            else samples_per_class
        )
        if coordinates.shape[0] <= requested:
            raise ValueError(f"Class {class_id} has no samples left for testing")
        permutation = generator.permutation(coordinates.shape[0])
        train = coordinates[permutation[:requested]]
        test = coordinates[permutation[requested:]]
        train_parts.append(train)
        test_parts.append(test)
        train_target_parts.append(
            np.full(train.shape[0], int(class_id) - 1, dtype=np.int64)
        )
        test_target_parts.append(
            np.full(test.shape[0], int(class_id) - 1, dtype=np.int64)
        )

    train_coordinates = np.concatenate(train_parts)
    test_coordinates = np.concatenate(test_parts)
    train_targets = np.concatenate(train_target_parts)
    test_targets = np.concatenate(test_target_parts)
    train_order = generator.permutation(train_coordinates.shape[0])
    test_order = generator.permutation(test_coordinates.shape[0])
    train_coordinates = train_coordinates[train_order]
    train_targets = train_targets[train_order]
    test_coordinates = test_coordinates[test_order]
    test_targets = test_targets[test_order]
    split_hash = _split_hash(
        train_coordinates,
        test_coordinates,
        train_targets,
        test_targets,
        seed,
    )
    return PaperRandomPixelSplit(
        train_coordinates=train_coordinates,
        test_coordinates=test_coordinates,
        train_targets=train_targets,
        test_targets=test_targets,
        seed=seed,
        samples_per_class=samples_per_class,
        rare_class_samples=rare_class_samples,
        split_sha256=split_hash,
    )


class ZeroPaddedNormalizedPatchDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """Extract all labeled centers after normalizing then zero-padding the cube."""

    def __init__(
        self,
        cube: ArrayLike,
        coordinates: ArrayLike,
        targets: ArrayLike,
        *,
        patch_size: int,
        standardizer: TrainOnlyStandardizer,
    ) -> None:
        cube_array = np.asarray(cube)
        self.coordinates = np.asarray(coordinates, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.int64)
        if cube_array.ndim != 3:
            raise ValueError("cube must have shape [height, width, bands]")
        if self.coordinates.ndim != 2 or self.coordinates.shape[1:] != (2,):
            raise ValueError("coordinates must have shape [N, 2]")
        if self.targets.shape != (self.coordinates.shape[0],):
            raise ValueError("targets must align one-to-one with coordinates")
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd integer")
        if standardizer.mean.size != cube_array.shape[-1]:
            raise ValueError("standardizer band count does not match cube")
        if self.coordinates.size:
            rows, columns = self.coordinates.T
            if (
                np.any(rows < 0)
                or np.any(rows >= cube_array.shape[0])
                or np.any(columns < 0)
                or np.any(columns >= cube_array.shape[1])
            ):
                raise ValueError("coordinates contain out-of-scene centers")
        self.patch_size = patch_size
        radius = patch_size // 2
        normalized = standardizer.transform(cube_array)
        self.padded_cube = np.pad(
            normalized,
            ((radius, radius), (radius, radius), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )

    def __len__(self) -> int:
        return int(self.coordinates.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row, column = (int(value) for value in self.coordinates[index])
        patch = self.padded_cube[
            row : row + self.patch_size,
            column : column + self.patch_size,
            :,
        ]
        patch_bhw = np.ascontiguousarray(patch.transpose(2, 0, 1))
        return (
            torch.from_numpy(patch_bhw),
            torch.tensor(int(self.targets[index]), dtype=torch.long),
            torch.tensor((row, column), dtype=torch.long),
        )


def save_paper_random_pixel_split(
    split: PaperRandomPixelSplit, path: str | Path
) -> Path:
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        train_coordinates=split.train_coordinates,
        test_coordinates=split.test_coordinates,
        train_targets=split.train_targets,
        test_targets=split.test_targets,
        seed=np.asarray(split.seed, dtype=np.int64),
        samples_per_class=np.asarray(split.samples_per_class, dtype=np.int64),
        rare_class_samples=np.asarray(split.rare_class_samples, dtype=np.int64),
        split_sha256=np.asarray(split.split_sha256),
    )
    return output


def load_paper_random_pixel_split(path: str | Path) -> PaperRandomPixelSplit:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Paper split not found: {source}")
    with np.load(source, allow_pickle=False) as payload:
        split = PaperRandomPixelSplit(
            train_coordinates=np.asarray(payload["train_coordinates"], dtype=np.int64),
            test_coordinates=np.asarray(payload["test_coordinates"], dtype=np.int64),
            train_targets=np.asarray(payload["train_targets"], dtype=np.int64),
            test_targets=np.asarray(payload["test_targets"], dtype=np.int64),
            seed=int(payload["seed"]),
            samples_per_class=int(payload["samples_per_class"]),
            rare_class_samples=int(payload["rare_class_samples"]),
            split_sha256=str(payload["split_sha256"]),
        )
    expected = _split_hash(
        split.train_coordinates,
        split.test_coordinates,
        split.train_targets,
        split.test_targets,
        split.seed,
    )
    if split.split_sha256 != expected:
        raise ValueError("paper random-pixel split hash mismatch")
    return split


def _split_hash(
    train_coordinates: NDArray[np.int64],
    test_coordinates: NDArray[np.int64],
    train_targets: NDArray[np.int64],
    test_targets: NDArray[np.int64],
    seed: int,
) -> str:
    digest = hashlib.sha256()
    for array in (
        train_coordinates,
        test_coordinates,
        train_targets,
        test_targets,
    ):
        digest.update(ndarray_sha256(array).encode("ascii"))
    digest.update(str(seed).encode("ascii"))
    return digest.hexdigest()
