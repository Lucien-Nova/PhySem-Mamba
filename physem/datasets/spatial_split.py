"""Deterministic region-level splits with patch-footprint leakage audits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from physem.datasets.normalization import ndarray_sha256
from physem.utils.hashing import stable_hash


_SPLIT_IDS = {"train": 1, "val": 2, "test": 3}


class SpatialSplitError(RuntimeError):
    """Raised when no spatially valid, class-complete split can be built."""


@dataclass(frozen=True)
class SplitAudit:
    """Center and full-patch intersection counts for one frozen split."""

    patch_size: int
    center_intersections: dict[str, int]
    footprint_intersections: dict[str, int]
    class_counts: dict[str, dict[int, int]]

    @property
    def passed(self) -> bool:
        """Return whether all center and patch-footprint intersections are empty."""
        return not any(self.center_intersections.values()) and not any(
            self.footprint_intersections.values()
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible audit record."""
        return {
            "patch_size": self.patch_size,
            "center_intersections": self.center_intersections,
            "footprint_intersections": self.footprint_intersections,
            "class_counts": {
                split: {str(key): value for key, value in counts.items()}
                for split, counts in self.class_counts.items()
            },
            "passed": self.passed,
        }


@dataclass(frozen=True)
class RegionSplit:
    """Frozen candidate-center masks derived from disjoint spatial ownership."""

    train_mask: NDArray[np.bool_]
    val_mask: NDArray[np.bool_]
    test_mask: NDArray[np.bool_]
    ownership: NDArray[np.int8]
    seed: int
    attempt: int
    block_size: int
    patch_size: int
    fractions: tuple[float, float, float]
    split_sha256: str
    audit: SplitAudit

    def mask(self, name: str) -> NDArray[np.bool_]:
        """Return a center mask by canonical split name."""
        if name == "train":
            return self.train_mask
        if name == "val":
            return self.val_mask
        if name == "test":
            return self.test_mask
        raise KeyError(f"Unknown split name: {name}")


@dataclass(frozen=True)
class KShotSelection:
    """Exactly K deterministic training coordinates per foreground class."""

    coordinates: NDArray[np.int64]
    class_ids: NDArray[np.int64]
    k: int
    seed: int
    selection_sha256: str


def create_regular_block_split(
    labels: ArrayLike,
    *,
    seed: int,
    patch_size: int = 15,
    block_size: int = 21,
    fractions: tuple[float, float, float] = (0.5, 0.2, 0.3),
    min_train_per_class: int = 20,
    min_eval_per_class: int = 1,
    max_attempts: int = 2_000,
) -> RegionSplit:
    """Search deterministic random block assignments until all constraints hold.

    A center is retained only when its complete patch belongs to one ownership
    region. Consequently, retained train/validation/test patch footprints are
    disjoint by construction and are independently checked before return.
    """
    label_array = _validate_labels(labels)
    _validate_odd_patch_size(patch_size)
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if min_train_per_class < 1 or min_eval_per_class < 1:
        raise ValueError("Minimum per-class counts must be positive")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    fraction_array = np.asarray(fractions, dtype=np.float64)
    if fraction_array.shape != (3,) or not np.isfinite(fraction_array).all():
        raise ValueError("fractions must contain three finite values")
    if np.any(fraction_array <= 0.0) or not np.isclose(fraction_array.sum(), 1.0):
        raise ValueError("fractions must be positive and sum to one")

    height, width = label_array.shape
    grid_height = (height + block_size - 1) // block_size
    grid_width = (width + block_size - 1) // block_size
    block_count = grid_height * grid_width
    assignment_counts = _fractional_counts(block_count, tuple(fraction_array))
    if any(count < 1 for count in assignment_counts):
        raise ValueError("Image has too few blocks to assign every split")
    base_assignment = np.concatenate(
        [
            np.full(count, split_id, dtype=np.int8)
            for count, split_id in zip(assignment_counts, (1, 2, 3), strict=True)
        ]
    )
    rng = np.random.default_rng(seed)
    num_classes = int(label_array.max())
    required = {
        "train": min_train_per_class,
        "val": min_eval_per_class,
        "test": min_eval_per_class,
    }

    for attempt in range(1, max_attempts + 1):
        block_assignment = base_assignment[rng.permutation(block_count)].reshape(
            grid_height, grid_width
        )
        ownership = np.repeat(
            np.repeat(block_assignment, block_size, axis=0), block_size, axis=1
        )[:height, :width]
        local_min = ndimage.minimum_filter(
            ownership,
            size=patch_size,
            mode="constant",
            cval=-1,
        )
        local_max = ndimage.maximum_filter(
            ownership,
            size=patch_size,
            mode="constant",
            cval=-1,
        )
        patch_stays_in_owner = local_min == local_max
        labeled = label_array > 0
        masks = {
            name: patch_stays_in_owner & labeled & (ownership == split_id)
            for name, split_id in _SPLIT_IDS.items()
        }
        counts = {
            name: _class_counts(label_array, mask, num_classes)
            for name, mask in masks.items()
        }
        if any(
            counts[name][class_id] < required[name]
            for name in _SPLIT_IDS
            for class_id in range(1, num_classes + 1)
        ):
            continue
        audit = audit_spatial_split(
            label_array,
            masks["train"],
            masks["val"],
            masks["test"],
            patch_size=patch_size,
        )
        if not audit.passed:
            raise AssertionError(
                "Internal error: ownership filtering produced overlapping footprints"
            )
        split_digest = stable_hash(
            {
                "mask_sha256": {
                    name: ndarray_sha256(mask) for name, mask in masks.items()
                },
                "ownership_sha256": ndarray_sha256(ownership),
                "seed": seed,
                "attempt": attempt,
                "block_size": block_size,
                "patch_size": patch_size,
                "fractions": fraction_array.tolist(),
            }
        )
        return RegionSplit(
            train_mask=masks["train"],
            val_mask=masks["val"],
            test_mask=masks["test"],
            ownership=ownership.astype(np.int8, copy=False),
            seed=seed,
            attempt=attempt,
            block_size=block_size,
            patch_size=patch_size,
            fractions=tuple(float(value) for value in fraction_array),  # type: ignore[arg-type]
            split_sha256=split_digest,
            audit=audit,
        )
    raise SpatialSplitError(
        f"No class-complete split found after {max_attempts} attempts for seed={seed}, "
        f"block_size={block_size}, patch_size={patch_size}. Try a smaller block size."
    )


def audit_spatial_split(
    labels: ArrayLike,
    train_mask: ArrayLike,
    val_mask: ArrayLike,
    test_mask: ArrayLike,
    *,
    patch_size: int,
) -> SplitAudit:
    """Audit pairwise center and complete patch-footprint intersections."""
    label_array = _validate_labels(labels)
    _validate_odd_patch_size(patch_size)
    masks = {
        "train": _validate_mask(train_mask, label_array.shape, "train_mask"),
        "val": _validate_mask(val_mask, label_array.shape, "val_mask"),
        "test": _validate_mask(test_mask, label_array.shape, "test_mask"),
    }
    for name, mask in masks.items():
        if np.any(mask & (label_array == 0)):
            raise ValueError(f"{name} contains background centers")
    footprints = {
        name: patch_footprint(mask, patch_size=patch_size)
        for name, mask in masks.items()
    }
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    centers = {
        f"{left}_{right}": int(np.count_nonzero(masks[left] & masks[right]))
        for left, right in pairs
    }
    footprint_intersections = {
        f"{left}_{right}": int(
            np.count_nonzero(footprints[left] & footprints[right])
        )
        for left, right in pairs
    }
    num_classes = int(label_array.max())
    counts = {
        name: _class_counts(label_array, mask, num_classes)
        for name, mask in masks.items()
    }
    return SplitAudit(
        patch_size=patch_size,
        center_intersections=centers,
        footprint_intersections=footprint_intersections,
        class_counts=counts,
    )


def patch_footprint(mask: ArrayLike, *, patch_size: int) -> NDArray[np.bool_]:
    """Return the union of all square patch pixels around selected centers."""
    _validate_odd_patch_size(patch_size)
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2 or mask_array.dtype != np.bool_:
        raise TypeError("Patch-center mask must be a two-dimensional boolean array")
    structure = np.ones((patch_size, patch_size), dtype=np.bool_)
    return ndimage.binary_dilation(mask_array, structure=structure)


def sample_k_shot(
    labels: ArrayLike,
    training_mask: ArrayLike,
    *,
    k: int,
    seed: int,
) -> KShotSelection:
    """Select exactly K coordinates per class from the training mask only."""
    label_array = _validate_labels(labels)
    mask = _validate_mask(training_mask, label_array.shape, "training_mask")
    if k < 1:
        raise ValueError("k must be positive")
    rng = np.random.default_rng(seed)
    coordinate_parts: list[NDArray[np.int64]] = []
    class_parts: list[NDArray[np.int64]] = []
    for class_id in range(1, int(label_array.max()) + 1):
        candidates = np.argwhere(mask & (label_array == class_id)).astype(np.int64)
        if candidates.shape[0] < k:
            raise SpatialSplitError(
                f"Class {class_id} has {candidates.shape[0]} training candidates, "
                f"fewer than requested k={k}"
            )
        chosen = candidates[rng.choice(candidates.shape[0], size=k, replace=False)]
        order = np.lexsort((chosen[:, 1], chosen[:, 0]))
        coordinate_parts.append(chosen[order])
        class_parts.append(np.full(k, class_id, dtype=np.int64))
    coordinates = np.concatenate(coordinate_parts, axis=0)
    class_ids = np.concatenate(class_parts, axis=0)
    selection_digest = stable_hash(
        {
            "coordinates_sha256": ndarray_sha256(coordinates),
            "class_ids_sha256": ndarray_sha256(class_ids),
            "training_mask_sha256": ndarray_sha256(mask),
            "k": k,
            "seed": seed,
        }
    )
    return KShotSelection(
        coordinates=coordinates,
        class_ids=class_ids,
        k=k,
        seed=seed,
        selection_sha256=selection_digest,
    )


def save_region_split(split: RegionSplit, path: str | Path) -> Path:
    """Persist one frozen region split as a non-pickle compressed NPZ."""
    output_path = Path(path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        train_mask=split.train_mask,
        val_mask=split.val_mask,
        test_mask=split.test_mask,
        ownership=split.ownership,
        seed=np.asarray(split.seed, dtype=np.int64),
        attempt=np.asarray(split.attempt, dtype=np.int64),
        block_size=np.asarray(split.block_size, dtype=np.int64),
        patch_size=np.asarray(split.patch_size, dtype=np.int64),
        fractions=np.asarray(split.fractions, dtype=np.float64),
        split_sha256=np.asarray(split.split_sha256),
    )
    return output_path


def load_region_split(path: str | Path, labels: ArrayLike) -> RegionSplit:
    """Load, recompute, and verify a frozen region split and its hash."""
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Region split not found: {input_path}")
    label_array = _validate_labels(labels)
    required_fields = {
        "train_mask",
        "val_mask",
        "test_mask",
        "ownership",
        "seed",
        "attempt",
        "block_size",
        "patch_size",
        "fractions",
        "split_sha256",
    }
    with np.load(input_path, allow_pickle=False) as payload:
        if set(payload.files) != required_fields:
            raise SpatialSplitError(
                f"Region split fields differ from schema: {sorted(payload.files)}"
            )
        train_mask = np.asarray(payload["train_mask"])
        val_mask = np.asarray(payload["val_mask"])
        test_mask = np.asarray(payload["test_mask"])
        ownership = np.asarray(payload["ownership"])
        seed = int(payload["seed"])
        attempt = int(payload["attempt"])
        block_size = int(payload["block_size"])
        patch_size = int(payload["patch_size"])
        fractions_array = np.asarray(payload["fractions"], dtype=np.float64)
        recorded_digest = str(payload["split_sha256"])
    masks = {
        "train": _validate_mask(train_mask, label_array.shape, "train_mask"),
        "val": _validate_mask(val_mask, label_array.shape, "val_mask"),
        "test": _validate_mask(test_mask, label_array.shape, "test_mask"),
    }
    if ownership.shape != label_array.shape or ownership.dtype != np.int8:
        raise SpatialSplitError("Ownership must be int8 with the label-map shape")
    if not np.isin(ownership, (1, 2, 3)).all():
        raise SpatialSplitError("Ownership contains values outside train/val/test IDs")
    if fractions_array.shape != (3,):
        raise SpatialSplitError("Stored fractions must have shape [3]")
    audit = audit_spatial_split(
        label_array,
        masks["train"],
        masks["val"],
        masks["test"],
        patch_size=patch_size,
    )
    if not audit.passed:
        raise SpatialSplitError("Stored region split fails patch-disjointness audit")
    computed_digest = stable_hash(
        {
            "mask_sha256": {
                name: ndarray_sha256(mask) for name, mask in masks.items()
            },
            "ownership_sha256": ndarray_sha256(ownership),
            "seed": seed,
            "attempt": attempt,
            "block_size": block_size,
            "patch_size": patch_size,
            "fractions": fractions_array.tolist(),
        }
    )
    if computed_digest != recorded_digest:
        raise SpatialSplitError(
            f"Region split hash mismatch: recorded {recorded_digest}, "
            f"computed {computed_digest}"
        )
    return RegionSplit(
        train_mask=masks["train"],
        val_mask=masks["val"],
        test_mask=masks["test"],
        ownership=ownership,
        seed=seed,
        attempt=attempt,
        block_size=block_size,
        patch_size=patch_size,
        fractions=tuple(float(value) for value in fractions_array),  # type: ignore[arg-type]
        split_sha256=computed_digest,
        audit=audit,
    )


def save_k_shot(selection: KShotSelection, path: str | Path) -> Path:
    """Persist one deterministic K-shot selection as a non-pickle NPZ."""
    output_path = Path(path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        coordinates=selection.coordinates,
        class_ids=selection.class_ids,
        k=np.asarray(selection.k, dtype=np.int64),
        seed=np.asarray(selection.seed, dtype=np.int64),
        selection_sha256=np.asarray(selection.selection_sha256),
    )
    return output_path


def load_k_shot(
    path: str | Path,
    labels: ArrayLike,
    training_mask: ArrayLike,
) -> KShotSelection:
    """Load and verify K-shot coordinates against their frozen training mask."""
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"K-shot selection not found: {input_path}")
    label_array = _validate_labels(labels)
    mask = _validate_mask(training_mask, label_array.shape, "training_mask")
    required_fields = {
        "coordinates",
        "class_ids",
        "k",
        "seed",
        "selection_sha256",
    }
    with np.load(input_path, allow_pickle=False) as payload:
        if set(payload.files) != required_fields:
            raise SpatialSplitError(
                f"K-shot fields differ from schema: {sorted(payload.files)}"
            )
        coordinates = np.asarray(payload["coordinates"])
        class_ids = np.asarray(payload["class_ids"])
        k = int(payload["k"])
        seed = int(payload["seed"])
        recorded_digest = str(payload["selection_sha256"])
    if coordinates.ndim != 2 or coordinates.shape[1:] != (2,):
        raise SpatialSplitError("K-shot coordinates must have shape [N, 2]")
    if coordinates.dtype != np.int64 or class_ids.dtype != np.int64:
        raise SpatialSplitError("K-shot coordinates and class IDs must be int64")
    if class_ids.shape != (coordinates.shape[0],) or k < 1:
        raise SpatialSplitError("K-shot class IDs or K value are malformed")
    rows, columns = coordinates[:, 0], coordinates[:, 1]
    if (
        np.any(rows < 0)
        or np.any(rows >= label_array.shape[0])
        or np.any(columns < 0)
        or np.any(columns >= label_array.shape[1])
    ):
        raise SpatialSplitError("K-shot coordinates fall outside the label map")
    if not mask[rows, columns].all():
        raise SpatialSplitError("K-shot coordinates include non-training centers")
    if not np.array_equal(label_array[rows, columns], class_ids):
        raise SpatialSplitError("K-shot class IDs do not match the label map")
    num_classes = int(label_array.max())
    counts = np.bincount(class_ids, minlength=num_classes + 1)
    if not np.array_equal(counts[1:], np.full(num_classes, k)):
        raise SpatialSplitError("K-shot selection does not contain exactly K per class")
    computed_digest = stable_hash(
        {
            "coordinates_sha256": ndarray_sha256(coordinates),
            "class_ids_sha256": ndarray_sha256(class_ids),
            "training_mask_sha256": ndarray_sha256(mask),
            "k": k,
            "seed": seed,
        }
    )
    if computed_digest != recorded_digest:
        raise SpatialSplitError(
            f"K-shot hash mismatch: recorded {recorded_digest}, "
            f"computed {computed_digest}"
        )
    return KShotSelection(
        coordinates=coordinates,
        class_ids=class_ids,
        k=k,
        seed=seed,
        selection_sha256=computed_digest,
    )


def _validate_labels(labels: ArrayLike) -> NDArray[np.integer]:
    array = np.asarray(labels)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise TypeError("Labels must be a two-dimensional integer array")
    if array.size == 0 or int(array.min()) != 0 or int(array.max()) < 1:
        raise ValueError("Labels must include background 0 and foreground classes")
    observed = np.unique(array)
    expected = np.arange(int(array.max()) + 1)
    if not np.array_equal(observed, expected):
        raise ValueError("Labels must contain consecutive IDs from 0 to max(label)")
    return array


def _validate_mask(
    mask: ArrayLike,
    shape: tuple[int, int],
    name: str,
) -> NDArray[np.bool_]:
    array = np.asarray(mask)
    if array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match labels {shape}")
    if array.dtype != np.bool_:
        raise TypeError(f"{name} must have boolean dtype")
    return array


def _validate_odd_patch_size(patch_size: int) -> None:
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")


def _class_counts(
    labels: NDArray[np.integer],
    mask: NDArray[np.bool_],
    num_classes: int,
) -> dict[int, int]:
    selected = labels[mask]
    counts = np.bincount(selected, minlength=num_classes + 1)
    return {class_id: int(counts[class_id]) for class_id in range(1, num_classes + 1)}


def _fractional_counts(
    total: int,
    fractions: tuple[float, float, float],
) -> tuple[int, int, int]:
    raw = np.asarray(fractions, dtype=np.float64) * total
    counts = np.floor(raw).astype(np.int64)
    remainder = total - int(counts.sum())
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:remainder]] += 1
    return tuple(int(value) for value in counts)  # type: ignore[return-value]
