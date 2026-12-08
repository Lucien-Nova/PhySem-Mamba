"""Boundary flags at labeled centers without materializing training patches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import binary_dilation

from physem.datasets.normalization import ndarray_sha256
from physem.utils.hashing import stable_hash


@dataclass(frozen=True)
class LabeledCenterBoundaryFlags:
    """Multi-width boolean boundary flags aligned to a labeled-center index."""

    widths: tuple[int, ...]
    flags: NDArray[np.bool_]
    connectivity: int
    include_background_boundaries: bool
    labeled_index_sha256: str
    boundary_sha256: str

    def for_width(self, width: int) -> NDArray[np.bool_]:
        """Return one immutable-width view aligned to labeled centers."""
        try:
            position = self.widths.index(width)
        except ValueError as error:
            raise KeyError(f"Boundary width was not cached: {width}") from error
        return self.flags[position]


def build_labeled_center_boundary_flags(
    tile_indices: ArrayLike,
    rows: ArrayLike,
    columns: ArrayLike,
    class_ids: ArrayLike,
    tile_shapes: Sequence[tuple[int, int]],
    *,
    labeled_index_sha256: str,
    widths: Sequence[int] = (1, 3, 5),
    connectivity: Literal[4, 8] = 4,
    include_background_boundaries: bool = True,
) -> LabeledCenterBoundaryFlags:
    """Rasterize labels per tile and sample deterministic boundary flags."""
    tiles = np.asarray(tile_indices)
    row_values = np.asarray(rows)
    column_values = np.asarray(columns)
    labels = np.asarray(class_ids)
    if not (
        tiles.ndim == row_values.ndim == column_values.ndim == labels.ndim == 1
        and tiles.shape == row_values.shape == column_values.shape == labels.shape
        and tiles.size > 0
    ):
        raise ValueError("Labeled-center arrays must be non-empty aligned vectors")
    if not all(np.issubdtype(values.dtype, np.integer) for values in (tiles, row_values, column_values, labels)):
        raise TypeError("Labeled-center arrays must contain integers")
    if np.any(labels <= 0):
        raise ValueError("class_ids must use positive foreground IDs")
    normalized_widths = tuple(int(width) for width in widths)
    if (
        not normalized_widths
        or len(set(normalized_widths)) != len(normalized_widths)
        or any(width < 1 or width % 2 == 0 for width in normalized_widths)
    ):
        raise ValueError("widths must contain unique positive odd integers")
    if connectivity not in {4, 8}:
        raise ValueError("connectivity must be 4 or 8")
    output = np.zeros((len(normalized_widths), labels.size), dtype=np.bool_)
    for tile_id, shape in enumerate(tile_shapes):
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("Every tile shape must be positive [height, width]")
        positions = np.flatnonzero(tiles == tile_id)
        if positions.size == 0:
            raise ValueError(f"Tile {tile_id} has no labeled centers")
        tile_rows = row_values[positions]
        tile_columns = column_values[positions]
        if (
            np.any(tile_rows < 0)
            or np.any(tile_columns < 0)
            or np.any(tile_rows >= shape[0])
            or np.any(tile_columns >= shape[1])
        ):
            raise ValueError(f"Tile {tile_id} contains out-of-bounds centers")
        raster = np.zeros(shape, dtype=labels.dtype)
        if np.unique(tile_rows.astype(np.int64) * shape[1] + tile_columns).size != positions.size:
            raise ValueError(f"Tile {tile_id} contains duplicate labeled coordinates")
        raster[tile_rows, tile_columns] = labels[positions]
        base = _transition_boundary(
            raster,
            connectivity=connectivity,
            include_background=include_background_boundaries,
        )
        for width_index, width in enumerate(normalized_widths):
            radius = (width - 1) // 2
            boundary = (
                base
                if radius == 0
                else binary_dilation(base, structure=np.ones((width, width), dtype=np.bool_))
            )
            output[width_index, positions] = boundary[tile_rows, tile_columns]
    digest = stable_hash(
        {
            "widths": list(normalized_widths),
            "flags_sha256": ndarray_sha256(output),
            "connectivity": connectivity,
            "include_background_boundaries": include_background_boundaries,
            "labeled_index_sha256": labeled_index_sha256,
        }
    )
    return LabeledCenterBoundaryFlags(
        widths=normalized_widths,
        flags=output,
        connectivity=connectivity,
        include_background_boundaries=include_background_boundaries,
        labeled_index_sha256=labeled_index_sha256,
        boundary_sha256=digest,
    )


def save_labeled_center_boundary_flags(
    flags: LabeledCenterBoundaryFlags, path: str | Path
) -> Path:
    """Persist a compact safe NPZ boundary index."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        widths=np.asarray(flags.widths, dtype=np.int64),
        flags=flags.flags,
        connectivity=np.asarray(flags.connectivity, dtype=np.int64),
        include_background_boundaries=np.asarray(
            flags.include_background_boundaries, dtype=np.bool_
        ),
        labeled_index_sha256=np.asarray(flags.labeled_index_sha256),
        boundary_sha256=np.asarray(flags.boundary_sha256),
    )
    return output


def load_labeled_center_boundary_flags(
    path: str | Path,
    *,
    expected_labeled_index_sha256: str,
) -> LabeledCenterBoundaryFlags:
    """Load and independently re-hash a boundary index."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {
            "widths",
            "flags",
            "connectivity",
            "include_background_boundaries",
            "labeled_index_sha256",
            "boundary_sha256",
        }
        if set(payload.files) != required:
            raise ValueError("Boundary-index fields differ from schema")
        widths = tuple(int(value) for value in payload["widths"])
        flags = np.asarray(payload["flags"])
        connectivity = int(payload["connectivity"])
        include_background = bool(payload["include_background_boundaries"])
        index_sha256 = str(payload["labeled_index_sha256"])
        recorded = str(payload["boundary_sha256"])
    if index_sha256 != expected_labeled_index_sha256:
        raise ValueError("Boundary index and labeled-center index differ")
    if flags.dtype != np.bool_ or flags.ndim != 2 or flags.shape[0] != len(widths):
        raise ValueError("Boundary flags must be boolean [widths, centers]")
    computed = stable_hash(
        {
            "widths": list(widths),
            "flags_sha256": ndarray_sha256(flags),
            "connectivity": connectivity,
            "include_background_boundaries": include_background,
            "labeled_index_sha256": index_sha256,
        }
    )
    if computed != recorded:
        raise ValueError("Boundary-index SHA256 mismatch")
    return LabeledCenterBoundaryFlags(
        widths=widths,
        flags=flags,
        connectivity=connectivity,
        include_background_boundaries=include_background,
        labeled_index_sha256=index_sha256,
        boundary_sha256=computed,
    )


def _transition_boundary(
    labels: NDArray[np.integer],
    *,
    connectivity: int,
    include_background: bool,
) -> NDArray[np.bool_]:
    boundary = np.zeros(labels.shape, dtype=np.bool_)
    pairs = (
        (np.s_[1:, :], np.s_[:-1, :]),
        (np.s_[:, 1:], np.s_[:, :-1]),
    )
    if connectivity == 8:
        pairs += (
            (np.s_[1:, 1:], np.s_[:-1, :-1]),
            (np.s_[1:, :-1], np.s_[:-1, 1:]),
        )
    for first_slice, second_slice in pairs:
        first = labels[first_slice]
        second = labels[second_slice]
        transition = first != second
        if include_background:
            transition &= (first > 0) | (second > 0)
        else:
            transition &= (first > 0) & (second > 0)
        boundary[first_slice] |= transition
        boundary[second_slice] |= transition
    return boundary
