"""Strict multi-tile ingestion for the Toulouse hyperspectral benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any, Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree
import torch
from torch.utils.data import Dataset

from physem.datasets.envi import EnviFormatError, EnviHeader, read_envi_header
from physem.datasets.normalization import TrainOnlyStandardizer, ndarray_sha256
from physem.utils.hashing import stable_hash


TOULOUSE_TILE_ORDER = ("3d", "1c", "3a", "5c", "1d", "9c", "1b", "1e", "3e")
TOULOUSE_CLASS_NAMES = (
    "Orange tile",
    "Dark tile",
    "Slate",
    "Clear fiber cement",
    "Dark fiber cement",
    "Sheet metal - dark painted sheet metal",
    "Clear painted sheet metal",
    "Dark asphalt",
    "Red asphalt",
    "Beige asphalt",
    "Green painted asphalt",
    "White road marking",
    "Cement",
    "Brown paving stone",
    "Clear paving stone",
    "Clear plastic cover",
    "Synthetic track",
    "Synthetic grass",
    "Healthy grass",
    "Stressed grass",
    "Tree",
    "Bare soil",
    "Gravels",
    "Rocks",
    "Green porous concrete",
    "Red porous concrete",
    "Seaweed",
    "Water - swimming pool",
    "Water",
    "Sorgho",
    "Wheat",
    "Field bean",
)
TOULOUSE_SOURCE_REVISION = "6fb50c53dc06e0a81dabb77f47cf69844bddf4d1"
TOULOUSE_SPLIT_SHA256: Mapping[int, str] = {
    1: "8f5bcbb47d06259638bbf75a4f1eec4d39493c842908d5182aa3dd6607361181",
    2: "a123260b46c64c3a8e9ef99da3a2d745f5955a3ef496340c4d169fbc5b932007",
    3: "0178dac788f9a84611bd3eaec76bceaf240d8bb43a9487f85cc59ef24969ea7d",
    4: "1f543cd06c00631d9bb54891f92d8ab35ad39dd51cffd80c6646c987c7c1793d",
    5: "f0c0e06564b9b9ae2c11738ee2f8573bd527ebe093102b30ba5d72858be7088d",
    6: "78a23faed00bf666922d419ef4f9b8b19adba2d9a10bc7f19c44b0299af9cc9a",
    7: "6e2955832838c0f6154801498eb9b862f1979c370a777d02fefa12e3f1d19399",
    8: "faed40d678c92fc6180e4c606aa3fe1ee676e275942d98f0f2b48d375c72563f",
}


class ToulouseFormatError(ValueError):
    """Raised when Toulouse data or official support metadata is inconsistent."""


@dataclass(frozen=True)
class ToulouseTile:
    """One validated raw two-dimensional Toulouse ENVI tile."""

    tile_id: str
    official_image_id: int
    data_path: Path
    header_path: Path
    header: EnviHeader
    transform: tuple[float, float, float, float, float, float]
    crs: str


@dataclass(frozen=True)
class ToulouseScene:
    """Validated nine-tile scene catalogue and exact 420-to-310 metadata."""

    root: Path
    tiles: tuple[ToulouseTile, ...]
    retained_band_indices: NDArray[np.int64]
    wavelength_nm: NDArray[np.float64]
    fwhm_nm: NDArray[np.float64]
    source_wavelength_nm: NDArray[np.float64]
    source_fwhm_nm: NDArray[np.float64]
    reflectance_scale: float
    ground_truth_path: Path
    official_split_paths: tuple[Path, ...]

    @property
    def name(self) -> str:
        """Return the canonical dataset key."""
        return "toulouse"

    @property
    def class_names(self) -> tuple[str, ...]:
        """Return the frozen zero-based class-name mapping."""
        return TOULOUSE_CLASS_NAMES

    @property
    def num_classes(self) -> int:
        """Return the 32 foreground material classes."""
        return len(TOULOUSE_CLASS_NAMES)

    @property
    def band_count(self) -> int:
        """Return the official retained-band count."""
        return int(self.retained_band_indices.size)

    @property
    def wavelength_trust_level(self) -> str:
        """Return trust A: wavelengths are preserved in original ENVI headers."""
        return "A"

    @property
    def physical_experiments_enabled(self) -> bool:
        """Return whether wavelength-physical experiments are permitted."""
        return True


@dataclass(frozen=True)
class ToulouseLabeledIndex:
    """Compact row-major index of rasterized foreground pixels across all tiles."""

    tile_indices: NDArray[np.uint8]
    rows: NDArray[np.int32]
    columns: NDArray[np.int32]
    class_ids: NDArray[np.uint8]
    group_ids: NDArray[np.uint16]
    index_sha256: str

    def __len__(self) -> int:
        return int(self.rows.size)


@dataclass(frozen=True)
class ToulouseGroupSplits:
    """Eight official group assignments converted from pinned pickles."""

    group_ids: NDArray[np.uint16]
    assignments: NDArray[np.int8]
    source_sha256: tuple[str, ...]
    split_table_sha256: str


@dataclass(frozen=True)
class ToulouseOfficialSplit:
    """Buffered sample indices for one official spatial split."""

    split_index: int
    patch_size: int
    train_indices: NDArray[np.int64]
    pool_indices: NDArray[np.int64]
    val_indices: NDArray[np.int64]
    test_indices: NDArray[np.int64]
    class_counts: dict[str, dict[int, int]]
    minimum_cross_split_chebyshev_m: dict[str, float]
    source_assignment_sha256: str
    split_sha256: str

    @property
    def audit_passed(self) -> bool:
        """Return whether all retained patch footprints are pairwise disjoint."""
        return all(
            distance >= self.patch_size
            for distance in self.minimum_cross_split_chebyshev_m.values()
        )


@dataclass(frozen=True)
class ToulouseNestedSpatialHoldout:
    """Custom train/development/confirmation blocks inside an official train pool.

    This is deliberately not an official Toulouse split.  Only groups assigned
    to official train or pool by ``source_split_index`` are eligible.  The
    official validation and test assignments are never exposed as samples.
    """

    protocol: str
    source_split_index: int
    patch_size: int
    block_size_m: int
    grid_offset_m: tuple[int, int]
    guard_m: int
    train_indices: NDArray[np.int64]
    development_indices: NDArray[np.int64]
    confirmation_indices: NDArray[np.int64]
    cell_x: NDArray[np.int64]
    cell_y: NDArray[np.int64]
    cell_roles: NDArray[np.int8]
    class_counts: dict[str, dict[int, int]]
    minimum_cross_role_chebyshev_m: dict[str, float]
    source_assignment_sha256: str
    labeled_index_sha256: str
    holdout_sha256: str

    @property
    def audit_passed(self) -> bool:
        """Return whether all retained patch footprints are pairwise disjoint."""
        return all(
            distance >= self.patch_size
            for distance in self.minimum_cross_role_chebyshev_m.values()
        )


@dataclass(frozen=True)
class ToulouseKShotSelection:
    """Exactly K samples per Toulouse foreground class."""

    sample_indices: NDArray[np.int64]
    class_ids: NDArray[np.int64]
    k: int
    seed: int
    selection_sha256: str


@dataclass(frozen=True)
class ToulouseTrainingCandidates:
    """Audited train candidates under one explicit Toulouse protocol."""

    protocol: str
    sample_indices: NDArray[np.int64]
    class_counts: dict[int, int]
    minimum_candidate_to_eval_chebyshev_m: dict[str, float]
    candidate_sha256: str


@dataclass
class ToulouseSparseChunkCache:
    """Sparse retained-band 2D chunks covering every labeled patch footprint."""

    root: Path
    chunk_size: int
    patch_radius: int
    labeled_index_sha256: str
    retained_band_indices_sha256: str
    tile_arrays: tuple[NDArray[np.int16], ...]
    chunk_keys: tuple[tuple[tuple[int, int], ...], ...]
    _lookups: tuple[dict[tuple[int, int], int], ...]

    def read_patch(
        self,
        index: ToulouseLabeledIndex,
        sample_index: int,
        *,
        patch_size: int,
    ) -> NDArray[np.int16]:
        """Reassemble one band-first patch from at most four spatial chunks."""
        if index.index_sha256 != self.labeled_index_sha256:
            raise ToulouseFormatError("Sparse chunk cache and labeled index differ")
        if (
            patch_size < 1
            or patch_size % 2 == 0
            or patch_size > 2 * self.patch_radius + 1
        ):
            raise ValueError(
                "Sparse cache supports positive odd patch sizes up to "
                f"{2 * self.patch_radius + 1}"
            )
        if sample_index < 0 or sample_index >= len(index):
            raise IndexError("Toulouse sample index is out of range")
        tile_index = int(index.tile_indices[sample_index])
        row = int(index.rows[sample_index])
        column = int(index.columns[sample_index])
        requested_radius = patch_size // 2
        row_start = row - requested_radius
        row_stop = row + requested_radius + 1
        column_start = column - requested_radius
        column_stop = column + requested_radius + 1
        output = np.empty(
            (self.tile_arrays[tile_index].shape[0], patch_size, patch_size),
            dtype=np.int16,
        )
        lookup = self._lookups[tile_index]
        cache = self.tile_arrays[tile_index]
        for chunk_row in range(
            row_start // self.chunk_size, (row_stop - 1) // self.chunk_size + 1
        ):
            chunk_global_row = chunk_row * self.chunk_size
            source_row_start = max(row_start, chunk_global_row)
            source_row_stop = min(row_stop, chunk_global_row + self.chunk_size)
            for chunk_column in range(
                column_start // self.chunk_size,
                (column_stop - 1) // self.chunk_size + 1,
            ):
                key = (chunk_row, chunk_column)
                if key not in lookup:
                    raise ToulouseFormatError(f"Sparse Toulouse chunk missing: {key}")
                chunk_global_column = chunk_column * self.chunk_size
                source_column_start = max(column_start, chunk_global_column)
                source_column_stop = min(
                    column_stop, chunk_global_column + self.chunk_size
                )
                output[
                    :,
                    source_row_start - row_start : source_row_stop - row_start,
                    source_column_start - column_start : source_column_stop
                    - column_start,
                ] = cache[
                    :,
                    lookup[key],
                    source_row_start - chunk_global_row : source_row_stop
                    - chunk_global_row,
                    source_column_start
                    - chunk_global_column : source_column_stop
                    - chunk_global_column,
                ]
        return output

    def close(self) -> None:
        """Close all memory-mapped sparse tile arrays."""
        for array in self.tile_arrays:
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()


def load_toulouse(root: str | Path) -> ToulouseScene:
    """Load and cross-check all raw tile, wavelength, BBL, GT, and split metadata."""
    scene_root = Path(root).resolve()
    if not scene_root.is_dir():
        raise FileNotFoundError(f"Toulouse root not found: {scene_root}")
    tile_records: list[ToulouseTile] = []
    source_wavelength: NDArray[np.float64] | None = None
    source_fwhm: NDArray[np.float64] | None = None
    reflectance_scale: float | None = None
    rasterio = _require_rasterio()
    for official_image_id, tile_id in enumerate(TOULOUSE_TILE_ORDER, start=1):
        headers = sorted(scene_root.glob(f"TLS_{tile_id}_*_reflectance_rect.hdr"))
        cubes = sorted(scene_root.glob(f"TLS_{tile_id}_*_reflectance_rect.bsq"))
        if len(headers) != 1 or len(cubes) != 1:
            raise ToulouseFormatError(
                f"Tile {tile_id} requires one HDR/BSQ pair; found "
                f"{len(headers)} HDR and {len(cubes)} BSQ"
            )
        if headers[0].stem != cubes[0].stem:
            raise ToulouseFormatError(f"Tile {tile_id} HDR/BSQ stems do not match")
        header = read_envi_header(headers[0])
        _validate_toulouse_header(header, cubes[0])
        wavelengths = _required_spectral_vector(header, "wavelength") * 1_000.0
        fwhm = _required_spectral_vector(header, "fwhm") * 1_000.0
        if source_wavelength is None:
            source_wavelength = wavelengths
            source_fwhm = fwhm
        elif not np.array_equal(wavelengths, source_wavelength) or not np.array_equal(
            fwhm, source_fwhm
        ):
            raise ToulouseFormatError(
                f"Tile {tile_id} wavelength/FWHM vectors differ from the first tile"
            )
        scale = _required_positive_float(header, "reflectance scale factor")
        if reflectance_scale is None:
            reflectance_scale = scale
        elif scale != reflectance_scale:
            raise ToulouseFormatError("Reflectance scale factor differs across tiles")
        with rasterio.open(cubes[0]) as source:
            if (source.height, source.width, source.count) != header.shape_hwb:
                raise ToulouseFormatError(f"GDAL and ENVI dimensions differ for {tile_id}")
            if source.crs is None or source.crs.to_epsg() != 32631:
                raise ToulouseFormatError(f"Tile {tile_id} must use EPSG:32631")
            if not np.allclose(source.res, (1.0, 1.0), rtol=0.0, atol=1e-12):
                raise ToulouseFormatError(f"Tile {tile_id} must have 1 m pixels")
            transform = (
                float(source.transform.a),
                float(source.transform.b),
                float(source.transform.c),
                float(source.transform.d),
                float(source.transform.e),
                float(source.transform.f),
            )
            crs = source.crs.to_string()
        tile_records.append(
            ToulouseTile(
                tile_id=tile_id,
                official_image_id=official_image_id,
                data_path=cubes[0],
                header_path=headers[0],
                header=header,
                transform=transform,
                crs=crs,
            )
        )
    if source_wavelength is None or source_fwhm is None or reflectance_scale is None:
        raise AssertionError("No Toulouse tile metadata was loaded")
    retained = _load_official_bad_band_list(
        scene_root / "metadata" / "tlse_metadata.txt", source_wavelength
    )
    ground_truth_path = scene_root / "ground_truth" / "ground_truth.shp"
    _validate_ground_truth_bundle(ground_truth_path)
    split_paths = tuple(
        scene_root / "default_splits" / f"split_{index}.pkl"
        for index in range(1, 9)
    )
    for path in split_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Official Toulouse split not found: {path}")
    return ToulouseScene(
        root=scene_root,
        tiles=tuple(tile_records),
        retained_band_indices=retained,
        wavelength_nm=source_wavelength[retained],
        fwhm_nm=source_fwhm[retained],
        source_wavelength_nm=source_wavelength,
        source_fwhm_nm=source_fwhm,
        reflectance_scale=reflectance_scale,
        ground_truth_path=ground_truth_path,
        official_split_paths=split_paths,
    )


def build_toulouse_labeled_index(scene: ToulouseScene) -> ToulouseLabeledIndex:
    """Rasterize official polygons one tile at a time and keep compact centers."""
    tile_parts: list[NDArray[np.uint8]] = []
    row_parts: list[NDArray[np.int32]] = []
    column_parts: list[NDArray[np.int32]] = []
    class_parts: list[NDArray[np.uint8]] = []
    group_parts: list[NDArray[np.uint16]] = []
    for tile_index, tile in enumerate(scene.tiles):
        material, groups = rasterize_toulouse_ground_truth(scene, tile_index)
        foreground = (material >= 1) & (material <= scene.num_classes) & (groups > 0)
        coordinates = np.argwhere(foreground)
        tile_parts.append(np.full(coordinates.shape[0], tile_index, dtype=np.uint8))
        row_parts.append(coordinates[:, 0].astype(np.int32, copy=False))
        column_parts.append(coordinates[:, 1].astype(np.int32, copy=False))
        class_parts.append(material[foreground].astype(np.uint8, copy=False))
        group_parts.append(groups[foreground].astype(np.uint16, copy=False))
    index = _new_labeled_index(
        np.concatenate(tile_parts),
        np.concatenate(row_parts),
        np.concatenate(column_parts),
        np.concatenate(class_parts),
        np.concatenate(group_parts),
    )
    observed_classes = np.unique(index.class_ids)
    if not np.array_equal(observed_classes, np.arange(1, scene.num_classes + 1)):
        raise ToulouseFormatError(
            f"Rasterized Toulouse classes differ from 1..32: {observed_classes.tolist()}"
        )
    return index


def rasterize_toulouse_ground_truth(
    scene: ToulouseScene,
    tile_index: int,
) -> tuple[NDArray[np.uint8], NDArray[np.uint16]]:
    """Rasterize material and group polygons using official row-order semantics."""
    if tile_index < 0 or tile_index >= len(scene.tiles):
        raise IndexError(f"Tile index out of range: {tile_index}")
    shapefile = _require_pyshp()
    rasterio = _require_rasterio()
    from affine import Affine

    tile = scene.tiles[tile_index]
    reader = shapefile.Reader(str(scene.ground_truth_path))
    shapes = [
        item
        for item in reader.iterShapeRecords()
        if _optional_integer(item.record["Image"]) == tile.official_image_id
    ]
    if not shapes:
        raise ToulouseFormatError(f"No GT polygons reference tile {tile.tile_id}")
    material_shapes: list[tuple[dict[str, object], int]] = []
    group_shapes: list[tuple[dict[str, object], int]] = []
    for item in shapes:
        material = _optional_integer(item.record["Material"])
        group = _optional_integer(item.record["Group"])
        if material is not None and material not in {*range(33), 40}:
            raise ToulouseFormatError(f"Unexpected Toulouse Material ID: {material}")
        if group is not None and group < 1:
            raise ToulouseFormatError(f"Unexpected Toulouse Group ID: {group}")
        geometry = item.shape.__geo_interface__
        material_shapes.append((geometry, 0 if material is None else material))
        group_shapes.append((geometry, 0 if group is None else group))
    transform = Affine(*tile.transform)
    out_shape = tile.header.shape_hwb[:2]
    material_array = rasterio.features.rasterize(
        material_shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    group_array = rasterio.features.rasterize(
        group_shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint16",
    )
    return (
        np.asarray(material_array, dtype=np.uint8),
        np.asarray(group_array, dtype=np.uint16),
    )


def load_pinned_toulouse_group_splits(
    scene: ToulouseScene,
) -> ToulouseGroupSplits:
    """Load official pickles only after their fixed-revision SHA256 values match."""
    group_ids = _ground_truth_group_ids(scene.ground_truth_path)
    assignments: list[NDArray[np.int8]] = []
    source_hashes: list[str] = []
    for split_index, path in enumerate(scene.official_split_paths, start=1):
        observed_hash = _sha256_file(path)
        expected_hash = TOULOUSE_SPLIT_SHA256[split_index]
        if observed_hash != expected_hash:
            raise ToulouseFormatError(
                f"Official split {split_index} hash mismatch: expected {expected_hash}, "
                f"found {observed_hash}"
            )
        with path.open("rb") as handle:
            loaded = pickle.load(handle)  # noqa: S301 - allowed only after pinned hash
        array = np.asarray(loaded)
        if array.shape != group_ids.shape or array.dtype != np.int64:
            raise ToulouseFormatError(
                f"Official split {split_index} must be int64[{group_ids.size}]"
            )
        if not np.isin(array, (0, 1, 2, 3)).all():
            raise ToulouseFormatError(f"Official split {split_index} has invalid set IDs")
        assignments.append(array.astype(np.int8))
        source_hashes.append(observed_hash)
    assignment_table = np.stack(assignments)
    digest = stable_hash(
        {
            "group_ids_sha256": ndarray_sha256(group_ids),
            "assignments_sha256": ndarray_sha256(assignment_table),
            "source_sha256": source_hashes,
            "source_revision": TOULOUSE_SOURCE_REVISION,
        }
    )
    return ToulouseGroupSplits(
        group_ids=group_ids,
        assignments=assignment_table,
        source_sha256=tuple(source_hashes),
        split_table_sha256=digest,
    )


def build_buffered_toulouse_split(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    group_splits: ToulouseGroupSplits,
    *,
    split_index: int,
    patch_size: int,
    require_train_all_classes: bool = True,
) -> ToulouseOfficialSplit:
    """Adapt one official group split with a world-coordinate patch buffer."""
    if split_index < 1 or split_index > 8:
        raise ValueError("split_index must be in 1..8")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    positions = np.searchsorted(group_splits.group_ids, index.group_ids)
    if np.any(positions >= group_splits.group_ids.size) or not np.array_equal(
        group_splits.group_ids[positions], index.group_ids
    ):
        raise ToulouseFormatError("Rasterized labeled index references an unknown Group ID")
    assignment = group_splits.assignments[split_index - 1, positions]
    all_indices = np.arange(len(index), dtype=np.int64)
    radius = patch_size // 2
    edge_safe = _edge_safe_mask(scene, index, radius)
    base = {
        "train": all_indices[(assignment == 0) & edge_safe],
        "pool": all_indices[(assignment == 1) & edge_safe],
        "val": all_indices[(assignment == 2) & edge_safe],
        "test": all_indices[(assignment == 3) & edge_safe],
    }
    world = _world_coordinates(scene, index)
    buffered: dict[str, NDArray[np.int64]] = {}
    supervised_names = ("train", "val", "test")
    for name in supervised_names:
        candidates = base[name]
        other_indices = np.concatenate(
            [base[other] for other in supervised_names if other != name]
        )
        distances = _nearest_chebyshev(world[candidates], world[other_indices])
        buffered[name] = candidates[distances >= patch_size]
    buffered["pool"] = base["pool"]
    minimum_distances = _cross_split_minimum_distances(world, buffered)
    class_counts = {
        name: _index_class_counts(index.class_ids, buffered[name], len(TOULOUSE_CLASS_NAMES))
        for name in ("train", "pool", "val", "test")
    }
    missing_train = [
        key for key, value in class_counts["train"].items() if value == 0
    ]
    if missing_train and require_train_all_classes:
        raise ToulouseFormatError(
            f"Official split {split_index} train loses classes after buffer: "
            f"{missing_train}"
        )
    source_assignment_hash = group_splits.source_sha256[split_index - 1]
    split_digest = stable_hash(
        {
            "split_index": split_index,
            "patch_size": patch_size,
            "indices_sha256": {
                name: ndarray_sha256(values) for name, values in buffered.items()
            },
            "labeled_index_sha256": index.index_sha256,
            "source_assignment_sha256": source_assignment_hash,
        }
    )
    result = ToulouseOfficialSplit(
        split_index=split_index,
        patch_size=patch_size,
        train_indices=buffered["train"],
        pool_indices=buffered["pool"],
        val_indices=buffered["val"],
        test_indices=buffered["test"],
        class_counts=class_counts,
        minimum_cross_split_chebyshev_m=minimum_distances,
        source_assignment_sha256=source_assignment_hash,
        split_sha256=split_digest,
    )
    if not result.audit_passed:
        raise AssertionError("Internal error: Toulouse patch buffer audit failed")
    return result


def build_toulouse_nested_spatial_holdout(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    group_splits: ToulouseGroupSplits,
    *,
    source_split_index: int,
    patch_size: int,
    block_size_m: int,
    grid_offset_m: tuple[int, int],
    guard_m: int,
    cell_x: ArrayLike,
    cell_y: ArrayLike,
    cell_roles: ArrayLike,
    require_all_classes: bool = True,
) -> ToulouseNestedSpatialHoldout:
    """Build a hashed nested spatial-block holdout without official eval samples.

    Roles are fixed per world-coordinate grid cell: 0=train, 1=development,
    and 2=confirmation.  A guard inside every retained cell makes samples from
    differently assigned cells patch-disjoint.  Role optimization belongs to a
    preparation script; this function only reconstructs and audits a supplied
    assignment.
    """
    protocol = "custom_nested_spatial_block_train_pool_v1"
    if source_split_index < 1 or source_split_index > 8:
        raise ValueError("source_split_index must be in 1..8")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    if block_size_m < patch_size:
        raise ValueError("block_size_m must be at least patch_size")
    if guard_m < 0 or 2 * guard_m >= block_size_m:
        raise ValueError("guard_m must leave a nonempty cell interior")
    if len(grid_offset_m) != 2:
        raise ValueError("grid_offset_m must contain x and y offsets")
    cells_x = np.asarray(cell_x)
    cells_y = np.asarray(cell_y)
    roles = np.asarray(cell_roles)
    if any(value.ndim != 1 for value in (cells_x, cells_y, roles)):
        raise TypeError("Nested Toulouse cell arrays must be one-dimensional")
    if not (cells_x.size == cells_y.size == roles.size) or cells_x.size == 0:
        raise ValueError("Nested Toulouse cell arrays must have equal nonzero size")
    if not np.issubdtype(cells_x.dtype, np.integer) or not np.issubdtype(
        cells_y.dtype, np.integer
    ):
        raise TypeError("Nested Toulouse cell coordinates must be integer arrays")
    cells_x = cells_x.astype(np.int64, copy=False)
    cells_y = cells_y.astype(np.int64, copy=False)
    roles = roles.astype(np.int8, copy=False)
    if not np.isin(roles, (0, 1, 2)).all():
        raise ValueError("Nested Toulouse cell roles must be 0, 1, or 2")
    cell_pairs = np.column_stack((cells_x, cells_y))
    if np.unique(cell_pairs, axis=0).shape[0] != cells_x.size:
        raise ValueError("Nested Toulouse grid cells must be unique")
    order = np.lexsort((cells_y, cells_x))
    cells_x = cells_x[order]
    cells_y = cells_y[order]
    roles = roles[order]

    positions = np.searchsorted(group_splits.group_ids, index.group_ids)
    if np.any(positions >= group_splits.group_ids.size) or not np.array_equal(
        group_splits.group_ids[positions], index.group_ids
    ):
        raise ToulouseFormatError("Rasterized labeled index references an unknown Group ID")
    # Only official train/pool roles are selected.  No official validation/test
    # center array is constructed or returned by this protocol.
    source_roles = group_splits.assignments[source_split_index - 1, positions]
    source_eligible = np.isin(source_roles, (0, 1))
    world = _world_coordinates(scene, index)
    offset = np.asarray(grid_offset_m, dtype=np.float64)
    grid = np.floor((world - offset) / float(block_size_m)).astype(np.int64)
    local = world - (grid.astype(np.float64) * float(block_size_m) + offset)
    guarded = (
        (local[:, 0] >= guard_m)
        & (local[:, 0] <= block_size_m - guard_m)
        & (local[:, 1] >= guard_m)
        & (local[:, 1] <= block_size_m - guard_m)
    )
    eligible = source_eligible & _edge_safe_mask(scene, index, patch_size // 2) & guarded
    eligible_indices = np.flatnonzero(eligible).astype(np.int64, copy=False)
    role_lookup = {
        (int(x), int(y)): int(role)
        for x, y, role in zip(cells_x, cells_y, roles, strict=True)
    }
    missing_cells = sorted(
        {
            (int(x), int(y))
            for x, y in grid[eligible_indices]
            if (int(x), int(y)) not in role_lookup
        }
    )
    if missing_cells:
        raise ToulouseFormatError(
            f"Nested Toulouse assignment omits {len(missing_cells)} eligible cells"
        )
    sample_roles = np.asarray(
        [role_lookup[(int(x), int(y))] for x, y in grid[eligible_indices]],
        dtype=np.int8,
    )
    split_indices = {
        "train": eligible_indices[sample_roles == 0],
        "development": eligible_indices[sample_roles == 1],
        "confirmation": eligible_indices[sample_roles == 2],
    }
    class_counts = {
        name: _index_class_counts(index.class_ids, values, len(TOULOUSE_CLASS_NAMES))
        for name, values in split_indices.items()
    }
    if require_all_classes:
        missing = {
            name: [class_id for class_id, count in counts.items() if count == 0]
            for name, counts in class_counts.items()
        }
        missing = {name: values for name, values in missing.items() if values}
        if missing:
            raise ToulouseFormatError(
                f"Nested Toulouse roles do not cover every class: {missing}"
            )
    minimum_distances = _nested_cross_role_minimum_distances(world, split_indices)
    source_hash = group_splits.source_sha256[source_split_index - 1]
    digest = stable_hash(
        {
            "protocol": protocol,
            "source_split_index": source_split_index,
            "patch_size": patch_size,
            "block_size_m": block_size_m,
            "grid_offset_m": [int(value) for value in grid_offset_m],
            "guard_m": guard_m,
            "indices_sha256": {
                name: ndarray_sha256(values) for name, values in split_indices.items()
            },
            "cell_x_sha256": ndarray_sha256(cells_x),
            "cell_y_sha256": ndarray_sha256(cells_y),
            "cell_roles_sha256": ndarray_sha256(roles),
            "labeled_index_sha256": index.index_sha256,
            "source_assignment_sha256": source_hash,
            "group_split_table_sha256": group_splits.split_table_sha256,
        }
    )
    result = ToulouseNestedSpatialHoldout(
        protocol=protocol,
        source_split_index=source_split_index,
        patch_size=patch_size,
        block_size_m=block_size_m,
        grid_offset_m=(int(grid_offset_m[0]), int(grid_offset_m[1])),
        guard_m=guard_m,
        train_indices=split_indices["train"],
        development_indices=split_indices["development"],
        confirmation_indices=split_indices["confirmation"],
        cell_x=cells_x,
        cell_y=cells_y,
        cell_roles=roles,
        class_counts=class_counts,
        minimum_cross_role_chebyshev_m=minimum_distances,
        source_assignment_sha256=source_hash,
        labeled_index_sha256=index.index_sha256,
        holdout_sha256=digest,
    )
    if not result.audit_passed:
        raise ToulouseFormatError("Nested Toulouse holdout fails patch-overlap audit")
    return result


def sample_toulouse_k_shot(
    index: ToulouseLabeledIndex,
    split: ToulouseOfficialSplit,
    *,
    k: int,
    seed: int,
) -> ToulouseKShotSelection:
    """Select exactly K deterministic samples per class from official train only."""
    return _sample_toulouse_candidates(
        index,
        split.train_indices,
        k=k,
        seed=seed,
    )


def sample_toulouse_nested_k_shot(
    index: ToulouseLabeledIndex,
    holdout: ToulouseNestedSpatialHoldout,
    *,
    k: int,
    seed: int,
) -> ToulouseKShotSelection:
    """Select exactly K samples per class from a nested holdout train role."""
    return _sample_toulouse_candidates(
        index,
        holdout.train_indices,
        k=k,
        seed=seed,
    )


def build_toulouse_t1_train_candidates(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    split: ToulouseOfficialSplit,
) -> ToulouseTrainingCandidates:
    """Build T1 candidates from official train plus evaluation-buffered pool.

    Pool centers become supervised candidates only after removing every center
    whose patch can overlap the frozen validation or test footprints. Official
    train, validation, and test indices remain unchanged.
    """
    world = _world_coordinates(scene, index)
    evaluation = np.concatenate((split.val_indices, split.test_indices))
    distances = _nearest_chebyshev(world[split.pool_indices], world[evaluation])
    safe_pool = split.pool_indices[distances >= split.patch_size]
    candidates = np.unique(
        np.concatenate((split.train_indices, safe_pool)).astype(np.int64, copy=False)
    )
    minimum = {
        "candidate_val": float(
            _nearest_chebyshev(world[candidates], world[split.val_indices]).min()
        ),
        "candidate_test": float(
            _nearest_chebyshev(world[candidates], world[split.test_indices]).min()
        ),
    }
    if any(value < split.patch_size for value in minimum.values()):
        raise AssertionError("Internal error: T1 candidates overlap evaluation patches")
    counts = _index_class_counts(
        index.class_ids, candidates, len(TOULOUSE_CLASS_NAMES)
    )
    digest = stable_hash(
        {
            "protocol": "official_train_plus_buffered_pool",
            "split_sha256": split.split_sha256,
            "sample_indices_sha256": ndarray_sha256(candidates),
            "labeled_index_sha256": index.index_sha256,
        }
    )
    return ToulouseTrainingCandidates(
        protocol="official_train_plus_buffered_pool",
        sample_indices=candidates,
        class_counts=counts,
        minimum_candidate_to_eval_chebyshev_m=minimum,
        candidate_sha256=digest,
    )


def sample_toulouse_t1_k_shot(
    index: ToulouseLabeledIndex,
    candidates: ToulouseTrainingCandidates,
    *,
    k: int,
    seed: int,
) -> ToulouseKShotSelection:
    """Select exactly K samples per class from audited T1 candidates."""
    if candidates.protocol != "official_train_plus_buffered_pool":
        raise ValueError("Unsupported Toulouse T1 candidate protocol")
    return _sample_toulouse_candidates(
        index,
        candidates.sample_indices,
        k=k,
        seed=seed,
    )


def _sample_toulouse_candidates(
    index: ToulouseLabeledIndex,
    candidate_indices: NDArray[np.int64],
    *,
    k: int,
    seed: int,
) -> ToulouseKShotSelection:
    """Sample one deterministic class-balanced selection from explicit candidates."""
    if k < 1:
        raise ValueError("k must be positive")
    candidates_all = _validate_sample_indices(candidate_indices, len(index))
    rng = np.random.default_rng(seed)
    selected_parts: list[NDArray[np.int64]] = []
    class_parts: list[NDArray[np.int64]] = []
    for class_id in range(1, len(TOULOUSE_CLASS_NAMES) + 1):
        candidates = candidates_all[index.class_ids[candidates_all] == class_id]
        if candidates.size < k:
            raise ToulouseFormatError(
                f"Toulouse class {class_id} has {candidates.size} train candidates, "
                f"fewer than k={k}"
            )
        chosen = candidates[rng.choice(candidates.size, size=k, replace=False)]
        order = np.lexsort(
            (index.columns[chosen], index.rows[chosen], index.tile_indices[chosen])
        )
        selected_parts.append(chosen[order])
        class_parts.append(np.full(k, class_id, dtype=np.int64))
    sample_indices = np.concatenate(selected_parts).astype(np.int64, copy=False)
    class_ids = np.concatenate(class_parts)
    digest = stable_hash(
        {
            "sample_indices_sha256": ndarray_sha256(sample_indices),
            "class_ids_sha256": ndarray_sha256(class_ids),
            "candidate_train_sha256": ndarray_sha256(candidates_all),
            "k": k,
            "seed": seed,
        }
    )
    return ToulouseKShotSelection(
        sample_indices=sample_indices,
        class_ids=class_ids,
        k=k,
        seed=seed,
        selection_sha256=digest,
    )


def fit_toulouse_train_only_standardizer(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    training_indices: ArrayLike,
    *,
    constant_tolerance: float = 1e-12,
    center_spectra_cache: ArrayLike | None = None,
) -> TrainOnlyStandardizer:
    """Fit spectral statistics only on explicitly supplied Toulouse train centers."""
    selected = _validate_sample_indices(training_indices, len(index))
    if selected.size < 2:
        raise ValueError("At least two Toulouse training samples are required")
    if center_spectra_cache is None:
        values = read_toulouse_center_spectra(scene, index, selected).astype(np.float64)
    else:
        cache = np.asarray(center_spectra_cache)
        if cache.shape != (scene.band_count, len(index)) or cache.dtype != np.int16:
            raise ToulouseFormatError(
                "Toulouse center cache must be int16[retained_bands,labeled_centers]"
            )
        values = cache[:, selected].T.astype(np.float64) / scene.reflectance_scale
    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    constant = np.flatnonzero(scale <= constant_tolerance)
    scale[constant] = 1.0
    return TrainOnlyStandardizer(
        mean=mean,
        scale=scale,
        sample_count=int(selected.size),
        constant_band_indices=tuple(int(value) for value in constant),
        training_mask_sha256=ndarray_sha256(selected),
    )


def read_toulouse_center_spectra(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    sample_indices: ArrayLike,
) -> NDArray[np.float32]:
    """Read retained-band center spectra from BSQ files without materializing cubes."""
    selected = _validate_sample_indices(sample_indices, len(index))
    output = np.empty((selected.size, scene.band_count), dtype=np.float32)
    for tile_index, tile in enumerate(scene.tiles):
        positions = np.flatnonzero(index.tile_indices[selected] == tile_index)
        if positions.size == 0:
            continue
        local_indices = selected[positions]
        cube_bhw = np.memmap(
            tile.data_path,
            dtype=tile.header.dtype,
            mode="r",
            offset=tile.header.header_offset,
            shape=(tile.header.bands, tile.header.lines, tile.header.samples),
        )
        samples = np.asarray(
            cube_bhw[
                scene.retained_band_indices[:, None],
                index.rows[local_indices][None, :],
                index.columns[local_indices][None, :],
            ].T,
            dtype=np.float32,
        )
        output[positions] = samples / scene.reflectance_scale
    if not np.isfinite(output).all():
        raise ToulouseFormatError("Toulouse center spectra contain NaN/Inf")
    return output


def build_toulouse_center_spectra_cache(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    path: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Sequentially cache only retained spectra at official labeled centers."""
    output_path = Path(path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.int16,
        shape=(scene.band_count, len(index)),
    )
    for tile_index, tile in enumerate(scene.tiles):
        positions = np.flatnonzero(index.tile_indices == tile_index)
        if positions.size == 0:
            raise ToulouseFormatError(f"Tile {tile.tile_id} has no labeled centers")
        rows = index.rows[positions]
        columns = index.columns[positions]
        cube_bhw = np.memmap(
            tile.data_path,
            dtype=tile.header.dtype,
            mode="r",
            offset=tile.header.header_offset,
            shape=(tile.header.bands, tile.header.lines, tile.header.samples),
        )
        for output_band, source_band in enumerate(scene.retained_band_indices):
            output[output_band, positions] = cube_bhw[int(source_band), rows, columns]
            if progress is not None and (
                output_band == 0
                or (output_band + 1) % 25 == 0
                or output_band + 1 == scene.band_count
            ):
                progress(
                    f"tile {tile_index + 1}/{len(scene.tiles)} {tile.tile_id}: "
                    f"band {output_band + 1}/{scene.band_count}"
                )
        output.flush()
    metadata = {
        "schema_version": 1,
        "orientation": "retained_band_by_labeled_center",
        "shape": [scene.band_count, len(index)],
        "dtype": np.dtype("int16").str,
        "labeled_index_sha256": index.index_sha256,
        "retained_band_indices_sha256": ndarray_sha256(scene.retained_band_indices),
        "reflectance_scale": scene.reflectance_scale,
        "source_revision": TOULOUSE_SOURCE_REVISION,
    }
    _center_cache_metadata_path(output_path).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_toulouse_center_spectra_cache(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    path: str | Path,
) -> NDArray[np.int16]:
    """Memory-map and verify the labeled-center spectral cache."""
    input_path = Path(path).resolve()
    metadata_path = _center_cache_metadata_path(input_path)
    if not input_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Toulouse center cache or metadata missing: {input_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": 1,
        "orientation": "retained_band_by_labeled_center",
        "shape": [scene.band_count, len(index)],
        "dtype": np.dtype("int16").str,
        "labeled_index_sha256": index.index_sha256,
        "retained_band_indices_sha256": ndarray_sha256(scene.retained_band_indices),
        "reflectance_scale": scene.reflectance_scale,
        "source_revision": TOULOUSE_SOURCE_REVISION,
    }
    if metadata != expected:
        raise ToulouseFormatError("Toulouse center-cache provenance differs from scene/index")
    array = np.load(input_path, mmap_mode="r", allow_pickle=False)
    if array.shape != (scene.band_count, len(index)) or array.dtype != np.int16:
        raise ToulouseFormatError("Toulouse center-cache array shape/dtype mismatch")
    return array


def build_toulouse_sparse_chunk_cache(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    root: str | Path,
    *,
    chunk_size: int = 64,
    patch_size: int = 15,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Build band-major sparse 2D chunks for all labeled patch footprints."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    cache_root = Path(root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    radius = patch_size // 2
    tile_metadata: list[dict[str, object]] = []
    for tile_index, tile in enumerate(scene.tiles):
        positions = np.flatnonzero(index.tile_indices == tile_index)
        positions = positions[
            (index.rows[positions] >= radius)
            & (index.rows[positions] < tile.header.lines - radius)
            & (index.columns[positions] >= radius)
            & (index.columns[positions] < tile.header.samples - radius)
        ]
        keys = _required_spatial_chunk_keys(
            index.rows[positions],
            index.columns[positions],
            chunk_size=chunk_size,
            radius=radius,
        )
        filename = f"tile_{tile.tile_id}_chunks.npy"
        output_path = cache_root / filename
        partial_path = cache_root / f".{filename}.partial.npy"
        output = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.int16,
            shape=(scene.band_count, len(keys), chunk_size, chunk_size),
        )
        cube_bhw = np.memmap(
            tile.data_path,
            dtype=tile.header.dtype,
            mode="r",
            offset=tile.header.header_offset,
            shape=(tile.header.bands, tile.header.lines, tile.header.samples),
        )
        for output_band, source_band in enumerate(scene.retained_band_indices):
            plane = cube_bhw[int(source_band)]
            for chunk_index, (chunk_row, chunk_column) in enumerate(keys):
                row_start = chunk_row * chunk_size
                column_start = chunk_column * chunk_size
                row_stop = min(row_start + chunk_size, tile.header.lines)
                column_stop = min(column_start + chunk_size, tile.header.samples)
                if row_stop - row_start != chunk_size or column_stop - column_start != chunk_size:
                    output[output_band, chunk_index].fill(0)
                output[
                    output_band,
                    chunk_index,
                    : row_stop - row_start,
                    : column_stop - column_start,
                ] = plane[row_start:row_stop, column_start:column_stop]
            if progress is not None and (
                output_band == 0
                or (output_band + 1) % 25 == 0
                or output_band + 1 == scene.band_count
            ):
                progress(
                    f"tile {tile_index + 1}/{len(scene.tiles)} {tile.tile_id}: "
                    f"band {output_band + 1}/{scene.band_count}, chunks={len(keys)}"
                )
        output.flush()
        del output
        partial_path.replace(output_path)
        tile_metadata.append(
            {
                "tile_id": tile.tile_id,
                "file": filename,
                "array_shape": [scene.band_count, len(keys), chunk_size, chunk_size],
                "file_bytes": output_path.stat().st_size,
                "chunk_keys": [list(key) for key in keys],
            }
        )
    metadata = {
        "schema_version": 1,
        "chunk_size": chunk_size,
        "patch_radius": radius,
        "dtype": np.dtype("int16").str,
        "labeled_index_sha256": index.index_sha256,
        "retained_band_indices_sha256": ndarray_sha256(scene.retained_band_indices),
        "source_revision": TOULOUSE_SOURCE_REVISION,
        "tiles": tile_metadata,
    }
    metadata["metadata_sha256"] = stable_hash(metadata)
    metadata_path = cache_root / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata_path


def load_toulouse_sparse_chunk_cache(
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    root: str | Path,
) -> ToulouseSparseChunkCache:
    """Load and validate a sparse Toulouse 2D spatial cache."""
    cache_root = Path(root).resolve()
    metadata_path = cache_root / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Toulouse sparse-cache metadata missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded_hash = metadata.pop("metadata_sha256", None)
    if not isinstance(recorded_hash, str) or stable_hash(metadata) != recorded_hash:
        raise ToulouseFormatError("Toulouse sparse-cache metadata SHA256 mismatch")
    required = {
        "schema_version",
        "chunk_size",
        "patch_radius",
        "dtype",
        "labeled_index_sha256",
        "retained_band_indices_sha256",
        "source_revision",
        "tiles",
    }
    if set(metadata) != required:
        raise ToulouseFormatError("Toulouse sparse-cache metadata fields differ")
    if (
        metadata["schema_version"] != 1
        or metadata["dtype"] != np.dtype("int16").str
        or metadata["labeled_index_sha256"] != index.index_sha256
        or metadata["retained_band_indices_sha256"]
        != ndarray_sha256(scene.retained_band_indices)
        or metadata["source_revision"] != TOULOUSE_SOURCE_REVISION
    ):
        raise ToulouseFormatError("Toulouse sparse-cache provenance differs")
    chunk_size = int(metadata["chunk_size"])
    patch_radius = int(metadata["patch_radius"])
    tile_records = metadata["tiles"]
    if not isinstance(tile_records, list) or len(tile_records) != len(scene.tiles):
        raise ToulouseFormatError("Toulouse sparse-cache tile count differs")
    arrays: list[NDArray[np.int16]] = []
    all_keys: list[tuple[tuple[int, int], ...]] = []
    lookups: list[dict[tuple[int, int], int]] = []
    for tile, record in zip(scene.tiles, tile_records, strict=True):
        if not isinstance(record, dict) or record.get("tile_id") != tile.tile_id:
            raise ToulouseFormatError("Toulouse sparse-cache tile order differs")
        keys = tuple(tuple(int(value) for value in key) for key in record["chunk_keys"])
        expected_shape = (scene.band_count, len(keys), chunk_size, chunk_size)
        if tuple(record["array_shape"]) != expected_shape:
            raise ToulouseFormatError("Toulouse sparse-cache recorded shape differs")
        path = cache_root / str(record["file"])
        if not path.is_file() or path.stat().st_size != int(record["file_bytes"]):
            raise ToulouseFormatError(f"Toulouse sparse-cache file size differs: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != expected_shape or array.dtype != np.int16:
            raise ToulouseFormatError(f"Toulouse sparse-cache array differs: {path}")
        arrays.append(array)
        all_keys.append(keys)
        lookups.append({key: position for position, key in enumerate(keys)})
    return ToulouseSparseChunkCache(
        root=cache_root,
        chunk_size=chunk_size,
        patch_radius=patch_radius,
        labeled_index_sha256=index.index_sha256,
        retained_band_indices_sha256=ndarray_sha256(scene.retained_band_indices),
        tile_arrays=tuple(arrays),
        chunk_keys=tuple(all_keys),
        _lookups=tuple(lookups),
    )


class ToulousePatchDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """Window-read normalized Toulouse patches from original BSQ tiles."""

    def __init__(
        self,
        scene: ToulouseScene,
        index: ToulouseLabeledIndex,
        sample_indices: ArrayLike,
        *,
        patch_size: int,
        standardizer: TrainOnlyStandardizer,
        spatial_cache: ToulouseSparseChunkCache | None = None,
    ) -> None:
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd integer")
        if standardizer.mean.size != scene.band_count:
            raise ValueError("Standardizer band count does not match Toulouse")
        self.scene = scene
        self.index = index
        self.sample_indices = _validate_sample_indices(sample_indices, len(index))
        self.patch_size = patch_size
        self.standardizer = standardizer
        self.spatial_cache = spatial_cache
        self._readers: dict[int, Any] = {}
        if spatial_cache is not None:
            if spatial_cache.labeled_index_sha256 != index.index_sha256:
                raise ValueError("Toulouse spatial cache and index differ")
            if spatial_cache.retained_band_indices_sha256 != ndarray_sha256(
                scene.retained_band_indices
            ):
                raise ValueError("Toulouse spatial cache and retained bands differ")
            if patch_size > 2 * spatial_cache.patch_radius + 1:
                raise ValueError("Toulouse spatial cache is smaller than requested patch")
        if not _edge_safe_mask(scene, index, patch_size // 2)[self.sample_indices].all():
            raise ValueError("At least one Toulouse sample cannot support a full patch")

    def __len__(self) -> int:
        return int(self.sample_indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_index = int(self.sample_indices[item])
        tile_index = int(self.index.tile_indices[sample_index])
        row = int(self.index.rows[sample_index])
        column = int(self.index.columns[sample_index])
        if self.spatial_cache is not None:
            patch_bhw = self.spatial_cache.read_patch(
                self.index, sample_index, patch_size=self.patch_size
            )
        else:
            reader = self._readers.get(tile_index)
            if reader is None:
                tile = self.scene.tiles[tile_index]
                reader = np.memmap(
                    tile.data_path,
                    dtype=tile.header.dtype,
                    mode="r",
                    offset=tile.header.header_offset,
                    shape=(tile.header.bands, tile.header.lines, tile.header.samples),
                )
                self._readers[tile_index] = reader
            radius = self.patch_size // 2
            patch_bhw = reader[
                self.scene.retained_band_indices,
                row - radius : row + radius + 1,
                column - radius : column + radius + 1,
            ]
        patch_bhw = np.asarray(patch_bhw, dtype=np.float32)
        if patch_bhw.shape != (
            self.scene.band_count,
            self.patch_size,
            self.patch_size,
        ):
            raise ToulouseFormatError(f"Incomplete Toulouse patch: {patch_bhw.shape}")
        reflectance_hwb = patch_bhw.transpose(1, 2, 0) / self.scene.reflectance_scale
        normalized = self.standardizer.transform(reflectance_hwb)
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
        target = torch.tensor(int(self.index.class_ids[sample_index]) - 1, dtype=torch.long)
        coordinate = torch.tensor((tile_index, row, column), dtype=torch.long)
        return tensor, target, coordinate

    def close(self) -> None:
        """Close process-local BSQ memory maps."""
        for reader in self._readers.values():
            reader._mmap.close()
        self._readers.clear()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_readers"] = {}
        return state

    def __del__(self) -> None:
        readers = getattr(self, "_readers", {})
        for reader in readers.values():
            reader._mmap.close()


def save_toulouse_labeled_index(index: ToulouseLabeledIndex, path: str | Path) -> Path:
    """Persist a compact Toulouse center index without pickle."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tile_indices=index.tile_indices,
        rows=index.rows,
        columns=index.columns,
        class_ids=index.class_ids,
        group_ids=index.group_ids,
        index_sha256=np.asarray(index.index_sha256),
    )
    return output


def load_toulouse_labeled_index(path: str | Path) -> ToulouseLabeledIndex:
    """Load and re-hash a persisted Toulouse center index."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {
            "tile_indices",
            "rows",
            "columns",
            "class_ids",
            "group_ids",
            "index_sha256",
        }
        if set(payload.files) != required:
            raise ToulouseFormatError("Toulouse labeled-index fields differ from schema")
        recorded = str(payload["index_sha256"])
        result = _new_labeled_index(
            np.asarray(payload["tile_indices"]),
            np.asarray(payload["rows"]),
            np.asarray(payload["columns"]),
            np.asarray(payload["class_ids"]),
            np.asarray(payload["group_ids"]),
        )
    if result.index_sha256 != recorded:
        raise ToulouseFormatError("Toulouse labeled-index SHA256 mismatch")
    return result


def save_toulouse_group_splits(splits: ToulouseGroupSplits, path: str | Path) -> Path:
    """Persist safely converted official group splits."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        group_ids=splits.group_ids,
        assignments=splits.assignments,
        source_sha256=np.asarray(splits.source_sha256),
        split_table_sha256=np.asarray(splits.split_table_sha256),
    )
    return output


def load_toulouse_group_splits(path: str | Path) -> ToulouseGroupSplits:
    """Load and verify safely converted Toulouse group assignments."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {
            "group_ids",
            "assignments",
            "source_sha256",
            "split_table_sha256",
        }
        if set(payload.files) != required:
            raise ToulouseFormatError("Toulouse group-split fields differ from schema")
        group_ids = np.asarray(payload["group_ids"])
        assignments = np.asarray(payload["assignments"])
        source_sha256 = tuple(str(value) for value in payload["source_sha256"])
        recorded = str(payload["split_table_sha256"])
    if group_ids.shape != (264,) or group_ids.dtype != np.uint16:
        raise ToulouseFormatError("Toulouse group IDs must be uint16[264]")
    if assignments.shape != (8, 264) or assignments.dtype != np.int8:
        raise ToulouseFormatError("Toulouse assignments must be int8[8,264]")
    if not np.isin(assignments, (0, 1, 2, 3)).all() or len(source_sha256) != 8:
        raise ToulouseFormatError("Toulouse group assignments or source hashes are invalid")
    computed = stable_hash(
        {
            "group_ids_sha256": ndarray_sha256(group_ids),
            "assignments_sha256": ndarray_sha256(assignments),
            "source_sha256": list(source_sha256),
            "source_revision": TOULOUSE_SOURCE_REVISION,
        }
    )
    if computed != recorded:
        raise ToulouseFormatError("Toulouse group-split SHA256 mismatch")
    return ToulouseGroupSplits(
        group_ids=group_ids,
        assignments=assignments,
        source_sha256=source_sha256,
        split_table_sha256=computed,
    )


def save_toulouse_official_split(
    split: ToulouseOfficialSplit, path: str | Path
) -> Path:
    """Persist one buffered official split as a safe compressed NPZ."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        split_index=np.asarray(split.split_index, dtype=np.int64),
        patch_size=np.asarray(split.patch_size, dtype=np.int64),
        train_indices=split.train_indices,
        pool_indices=split.pool_indices,
        val_indices=split.val_indices,
        test_indices=split.test_indices,
        source_assignment_sha256=np.asarray(split.source_assignment_sha256),
        split_sha256=np.asarray(split.split_sha256),
    )
    return output


def load_toulouse_official_split(
    path: str | Path,
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
) -> ToulouseOfficialSplit:
    """Load and independently re-audit a buffered official split."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {
            "split_index",
            "patch_size",
            "train_indices",
            "pool_indices",
            "val_indices",
            "test_indices",
            "source_assignment_sha256",
            "split_sha256",
        }
        if set(payload.files) != required:
            raise ToulouseFormatError("Toulouse official-split fields differ from schema")
        split_index = int(payload["split_index"])
        patch_size = int(payload["patch_size"])
        split_indices = {
            name: np.asarray(payload[field])
            for name, field in (
                ("train", "train_indices"),
                ("pool", "pool_indices"),
                ("val", "val_indices"),
                ("test", "test_indices"),
            )
        }
        source_hash = str(payload["source_assignment_sha256"])
        recorded = str(payload["split_sha256"])
    if split_index < 1 or split_index > 8 or patch_size < 1 or patch_size % 2 == 0:
        raise ToulouseFormatError("Toulouse split index or patch size is invalid")
    for name, values in split_indices.items():
        if values.dtype != np.int64:
            raise ToulouseFormatError(f"Toulouse {name} indices must use int64")
        _validate_sample_indices(values, len(index))
    supervised = np.concatenate(
        [split_indices[name] for name in ("train", "val", "test")]
    )
    if np.unique(supervised).size != supervised.size:
        raise ToulouseFormatError("Toulouse supervised split centers intersect")
    if not _edge_safe_mask(scene, index, patch_size // 2)[supervised].all():
        raise ToulouseFormatError("Toulouse split contains edge-unsafe patch centers")
    world = _world_coordinates(scene, index)
    minimum_distances = _cross_split_minimum_distances(world, split_indices)
    class_counts = {
        name: _index_class_counts(index.class_ids, split_indices[name], len(TOULOUSE_CLASS_NAMES))
        for name in ("train", "pool", "val", "test")
    }
    computed = stable_hash(
        {
            "split_index": split_index,
            "patch_size": patch_size,
            "indices_sha256": {
                name: ndarray_sha256(values) for name, values in split_indices.items()
            },
            "labeled_index_sha256": index.index_sha256,
            "source_assignment_sha256": source_hash,
        }
    )
    if computed != recorded:
        raise ToulouseFormatError("Toulouse official-split SHA256 mismatch")
    result = ToulouseOfficialSplit(
        split_index=split_index,
        patch_size=patch_size,
        train_indices=split_indices["train"],
        pool_indices=split_indices["pool"],
        val_indices=split_indices["val"],
        test_indices=split_indices["test"],
        class_counts=class_counts,
        minimum_cross_split_chebyshev_m=minimum_distances,
        source_assignment_sha256=source_hash,
        split_sha256=computed,
    )
    if not result.audit_passed:
        raise ToulouseFormatError("Toulouse official split fails patch-overlap audit")
    return result


def save_toulouse_nested_spatial_holdout(
    holdout: ToulouseNestedSpatialHoldout, path: str | Path
) -> Path:
    """Persist one custom nested Toulouse holdout as a safe compressed NPZ."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        protocol=np.asarray(holdout.protocol),
        source_split_index=np.asarray(holdout.source_split_index, dtype=np.int64),
        patch_size=np.asarray(holdout.patch_size, dtype=np.int64),
        block_size_m=np.asarray(holdout.block_size_m, dtype=np.int64),
        grid_offset_m=np.asarray(holdout.grid_offset_m, dtype=np.int64),
        guard_m=np.asarray(holdout.guard_m, dtype=np.int64),
        cell_x=holdout.cell_x,
        cell_y=holdout.cell_y,
        cell_roles=holdout.cell_roles,
        source_assignment_sha256=np.asarray(holdout.source_assignment_sha256),
        labeled_index_sha256=np.asarray(holdout.labeled_index_sha256),
        holdout_sha256=np.asarray(holdout.holdout_sha256),
    )
    return output


def load_toulouse_nested_spatial_holdout(
    path: str | Path,
    scene: ToulouseScene,
    index: ToulouseLabeledIndex,
    group_splits: ToulouseGroupSplits,
) -> ToulouseNestedSpatialHoldout:
    """Load and independently reconstruct a custom nested Toulouse holdout."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {
            "protocol",
            "source_split_index",
            "patch_size",
            "block_size_m",
            "grid_offset_m",
            "guard_m",
            "cell_x",
            "cell_y",
            "cell_roles",
            "source_assignment_sha256",
            "labeled_index_sha256",
            "holdout_sha256",
        }
        if set(payload.files) != required:
            raise ToulouseFormatError("Nested Toulouse holdout fields differ from schema")
        protocol = str(payload["protocol"])
        source_split_index = int(payload["source_split_index"])
        patch_size = int(payload["patch_size"])
        block_size_m = int(payload["block_size_m"])
        grid_offset_array = np.asarray(payload["grid_offset_m"])
        guard_m = int(payload["guard_m"])
        cell_x = np.asarray(payload["cell_x"])
        cell_y = np.asarray(payload["cell_y"])
        cell_roles = np.asarray(payload["cell_roles"])
        source_hash = str(payload["source_assignment_sha256"])
        index_hash = str(payload["labeled_index_sha256"])
        recorded = str(payload["holdout_sha256"])
    if protocol != "custom_nested_spatial_block_train_pool_v1":
        raise ToulouseFormatError("Unsupported nested Toulouse protocol")
    if grid_offset_array.shape != (2,) or not np.issubdtype(
        grid_offset_array.dtype, np.integer
    ):
        raise ToulouseFormatError("Nested Toulouse grid offset must contain two integers")
    if index_hash != index.index_sha256:
        raise ToulouseFormatError("Nested Toulouse holdout and labeled index differ")
    result = build_toulouse_nested_spatial_holdout(
        scene,
        index,
        group_splits,
        source_split_index=source_split_index,
        patch_size=patch_size,
        block_size_m=block_size_m,
        grid_offset_m=(int(grid_offset_array[0]), int(grid_offset_array[1])),
        guard_m=guard_m,
        cell_x=cell_x,
        cell_y=cell_y,
        cell_roles=cell_roles,
    )
    if result.source_assignment_sha256 != source_hash:
        raise ToulouseFormatError("Nested Toulouse source assignment hash mismatch")
    if result.holdout_sha256 != recorded:
        raise ToulouseFormatError("Nested Toulouse holdout SHA256 mismatch")
    return result


def save_toulouse_k_shot(
    selection: ToulouseKShotSelection, path: str | Path
) -> Path:
    """Persist one Toulouse K-shot selection as a safe compressed NPZ."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        sample_indices=selection.sample_indices,
        class_ids=selection.class_ids,
        k=np.asarray(selection.k, dtype=np.int64),
        seed=np.asarray(selection.seed, dtype=np.int64),
        selection_sha256=np.asarray(selection.selection_sha256),
    )
    return output


def load_toulouse_k_shot(
    path: str | Path,
    index: ToulouseLabeledIndex,
    split: ToulouseOfficialSplit,
) -> ToulouseKShotSelection:
    """Load and verify an exactly-K Toulouse selection against official train."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {"sample_indices", "class_ids", "k", "seed", "selection_sha256"}
        if set(payload.files) != required:
            raise ToulouseFormatError("Toulouse K-shot fields differ from schema")
        sample_indices = np.asarray(payload["sample_indices"])
        class_ids = np.asarray(payload["class_ids"])
        k = int(payload["k"])
        seed = int(payload["seed"])
        recorded = str(payload["selection_sha256"])
    if sample_indices.dtype != np.int64 or class_ids.dtype != np.int64:
        raise ToulouseFormatError("Toulouse K-shot arrays must use int64")
    _validate_sample_indices(sample_indices, len(index))
    if class_ids.shape != sample_indices.shape or k < 1:
        raise ToulouseFormatError("Toulouse K-shot class IDs or k are invalid")
    if not np.isin(sample_indices, split.train_indices).all():
        raise ToulouseFormatError("Toulouse K-shot contains a non-training sample")
    if not np.array_equal(index.class_ids[sample_indices], class_ids):
        raise ToulouseFormatError("Toulouse K-shot class IDs differ from GT")
    counts = np.bincount(class_ids, minlength=len(TOULOUSE_CLASS_NAMES) + 1)
    if not np.array_equal(counts[1:], np.full(len(TOULOUSE_CLASS_NAMES), k)):
        raise ToulouseFormatError("Toulouse K-shot is not exactly K per class")
    computed = stable_hash(
        {
            "sample_indices_sha256": ndarray_sha256(sample_indices),
            "class_ids_sha256": ndarray_sha256(class_ids),
            "candidate_train_sha256": ndarray_sha256(split.train_indices),
            "k": k,
            "seed": seed,
        }
    )
    if computed != recorded:
        raise ToulouseFormatError("Toulouse K-shot SHA256 mismatch")
    return ToulouseKShotSelection(
        sample_indices=sample_indices,
        class_ids=class_ids,
        k=k,
        seed=seed,
        selection_sha256=computed,
    )


def load_toulouse_t1_k_shot(
    path: str | Path,
    index: ToulouseLabeledIndex,
    candidates: ToulouseTrainingCandidates,
) -> ToulouseKShotSelection:
    """Load and verify an exactly-K selection against audited T1 candidates."""
    if candidates.protocol != "official_train_plus_buffered_pool":
        raise ValueError("Unsupported Toulouse T1 candidate protocol")
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {"sample_indices", "class_ids", "k", "seed", "selection_sha256"}
        if set(payload.files) != required:
            raise ToulouseFormatError("Toulouse T1 K-shot fields differ from schema")
        sample_indices = np.asarray(payload["sample_indices"])
        class_ids = np.asarray(payload["class_ids"])
        k = int(payload["k"])
        seed = int(payload["seed"])
        recorded = str(payload["selection_sha256"])
    if sample_indices.dtype != np.int64 or class_ids.dtype != np.int64:
        raise ToulouseFormatError("Toulouse T1 K-shot arrays must use int64")
    _validate_sample_indices(sample_indices, len(index))
    if class_ids.shape != sample_indices.shape or k < 1:
        raise ToulouseFormatError("Toulouse T1 K-shot class IDs or k are invalid")
    if not np.isin(sample_indices, candidates.sample_indices).all():
        raise ToulouseFormatError("Toulouse T1 K-shot contains a non-candidate sample")
    if not np.array_equal(index.class_ids[sample_indices], class_ids):
        raise ToulouseFormatError("Toulouse T1 K-shot class IDs differ from GT")
    counts = np.bincount(class_ids, minlength=len(TOULOUSE_CLASS_NAMES) + 1)
    if not np.array_equal(counts[1:], np.full(len(TOULOUSE_CLASS_NAMES), k)):
        raise ToulouseFormatError("Toulouse T1 K-shot is not exactly K per class")
    computed = stable_hash(
        {
            "sample_indices_sha256": ndarray_sha256(sample_indices),
            "class_ids_sha256": ndarray_sha256(class_ids),
            "candidate_train_sha256": ndarray_sha256(candidates.sample_indices),
            "k": k,
            "seed": seed,
        }
    )
    if computed != recorded:
        raise ToulouseFormatError("Toulouse T1 K-shot SHA256 mismatch")
    return ToulouseKShotSelection(
        sample_indices=sample_indices,
        class_ids=class_ids,
        k=k,
        seed=seed,
        selection_sha256=computed,
    )


def load_toulouse_nested_k_shot(
    path: str | Path,
    index: ToulouseLabeledIndex,
    holdout: ToulouseNestedSpatialHoldout,
) -> ToulouseKShotSelection:
    """Load and verify an exactly-K selection against a nested train role."""
    with np.load(Path(path).resolve(), allow_pickle=False) as payload:
        required = {"sample_indices", "class_ids", "k", "seed", "selection_sha256"}
        if set(payload.files) != required:
            raise ToulouseFormatError("Nested Toulouse K-shot fields differ from schema")
        sample_indices = np.asarray(payload["sample_indices"])
        class_ids = np.asarray(payload["class_ids"])
        k = int(payload["k"])
        seed = int(payload["seed"])
        recorded = str(payload["selection_sha256"])
    if sample_indices.dtype != np.int64 or class_ids.dtype != np.int64:
        raise ToulouseFormatError("Nested Toulouse K-shot arrays must use int64")
    _validate_sample_indices(sample_indices, len(index))
    if class_ids.shape != sample_indices.shape or k < 1:
        raise ToulouseFormatError("Nested Toulouse K-shot class IDs or k are invalid")
    if not np.isin(sample_indices, holdout.train_indices).all():
        raise ToulouseFormatError("Nested Toulouse K-shot contains a non-training sample")
    if not np.array_equal(index.class_ids[sample_indices], class_ids):
        raise ToulouseFormatError("Nested Toulouse K-shot class IDs differ from GT")
    counts = np.bincount(class_ids, minlength=len(TOULOUSE_CLASS_NAMES) + 1)
    if not np.array_equal(counts[1:], np.full(len(TOULOUSE_CLASS_NAMES), k)):
        raise ToulouseFormatError("Nested Toulouse K-shot is not exactly K per class")
    computed = stable_hash(
        {
            "sample_indices_sha256": ndarray_sha256(sample_indices),
            "class_ids_sha256": ndarray_sha256(class_ids),
            "candidate_train_sha256": ndarray_sha256(holdout.train_indices),
            "k": k,
            "seed": seed,
        }
    )
    if computed != recorded:
        raise ToulouseFormatError("Nested Toulouse K-shot SHA256 mismatch")
    return ToulouseKShotSelection(
        sample_indices=sample_indices,
        class_ids=class_ids,
        k=k,
        seed=seed,
        selection_sha256=computed,
    )


def _validate_toulouse_header(header: EnviHeader, cube_path: Path) -> None:
    if header.bands != 420 or header.interleave != "bsq" or header.data_type != 2:
        raise ToulouseFormatError("Toulouse raw tiles must be 420-band BSQ int16")
    if header.fields.get("wavelength units", "").strip().lower() != "microns":
        raise ToulouseFormatError("Toulouse wavelength units must be microns")
    expected_bytes = (
        header.header_offset
        + header.lines * header.samples * header.bands * header.dtype.itemsize
    )
    if cube_path.stat().st_size != expected_bytes:
        raise ToulouseFormatError(f"Toulouse BSQ byte size mismatch: {cube_path}")


def _required_spectral_vector(header: EnviHeader, field: str) -> NDArray[np.float64]:
    values = header.numeric_list(field)
    if values is None or len(values) != header.bands:
        raise ToulouseFormatError(f"Toulouse {field} must contain 420 values")
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise ToulouseFormatError(f"Toulouse {field} must be finite and positive")
    if field == "wavelength" and not np.all(np.diff(array) > 0.0):
        raise ToulouseFormatError("Toulouse wavelengths must be strictly increasing")
    return array


def _required_positive_float(header: EnviHeader, field: str) -> float:
    try:
        value = float(header.fields[field])
    except (KeyError, ValueError) as error:
        raise ToulouseFormatError(f"Invalid required ENVI field: {field}") from error
    if not np.isfinite(value) or value <= 0.0:
        raise ToulouseFormatError(f"ENVI field {field} must be positive")
    return value


def _load_official_bad_band_list(
    path: Path, source_wavelength_nm: NDArray[np.float64]
) -> NDArray[np.int64]:
    if not path.is_file():
        raise FileNotFoundError(f"Official Toulouse spectral metadata not found: {path}")
    table = np.loadtxt(path, skiprows=1, dtype=str)
    if table.shape != (420, 4):
        raise ToulouseFormatError(f"Official Toulouse metadata must be 420x4: {table.shape}")
    try:
        metadata_wavelength_nm = table[:, 0].astype(np.float64) * 1_000.0
    except ValueError as error:
        raise ToulouseFormatError("Official Toulouse wavelengths are non-numeric") from error
    if not np.allclose(
        metadata_wavelength_nm,
        source_wavelength_nm,
        rtol=0.0,
        atol=5e-4,
    ):
        raise ToulouseFormatError("Official BBL wavelengths do not match ENVI headers")
    if not np.isin(table[:, 1], ("True", "False")).all():
        raise ToulouseFormatError("Official Toulouse BBL must contain True/False")
    retained = np.flatnonzero(table[:, 1] == "True").astype(np.int64)
    if retained.size != 310:
        raise ToulouseFormatError(f"Official Toulouse BBL retains {retained.size}, not 310")
    return retained


def _validate_ground_truth_bundle(shp_path: Path) -> None:
    for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        path = shp_path.with_suffix(suffix)
        if not path.is_file():
            raise FileNotFoundError(f"Toulouse GT component not found: {path}")
    projection = shp_path.with_suffix(".prj").read_text(encoding="utf-8").upper()
    required = ("UTM_ZONE_31N", "WGS_1984", 'UNIT["METER",1.0]')
    if not all(token in projection for token in required):
        raise ToulouseFormatError("Toulouse GT projection is not WGS84 UTM zone 31N")


def _ground_truth_group_ids(path: Path) -> NDArray[np.uint16]:
    shapefile = _require_pyshp()
    reader = shapefile.Reader(str(path))
    values = {
        value
        for record in reader.iterRecords()
        if (value := _optional_integer(record["Group"])) is not None
    }
    result = np.asarray(sorted(values), dtype=np.uint16)
    if result.shape != (264,):
        raise ToulouseFormatError(f"Official Toulouse GT must have 264 Groups: {result.size}")
    return result


def _new_labeled_index(
    tile_indices: NDArray[np.generic],
    rows: NDArray[np.generic],
    columns: NDArray[np.generic],
    class_ids: NDArray[np.generic],
    group_ids: NDArray[np.generic],
) -> ToulouseLabeledIndex:
    arrays = (tile_indices, rows, columns, class_ids, group_ids)
    if any(array.ndim != 1 for array in arrays):
        raise ToulouseFormatError("Toulouse labeled-index arrays must be one-dimensional")
    if len({array.size for array in arrays}) != 1 or rows.size == 0:
        raise ToulouseFormatError("Toulouse labeled-index arrays must have equal nonzero size")
    expected_dtypes = (np.dtype("uint8"), np.dtype("int32"), np.dtype("int32"), np.dtype("uint8"), np.dtype("uint16"))
    if tuple(array.dtype for array in arrays) != expected_dtypes:
        raise ToulouseFormatError("Toulouse labeled-index array dtypes differ from schema")
    digest = stable_hash(
        {
            "tile_indices": ndarray_sha256(tile_indices),
            "rows": ndarray_sha256(rows),
            "columns": ndarray_sha256(columns),
            "class_ids": ndarray_sha256(class_ids),
            "group_ids": ndarray_sha256(group_ids),
        }
    )
    return ToulouseLabeledIndex(
        tile_indices=tile_indices,
        rows=rows,
        columns=columns,
        class_ids=class_ids,
        group_ids=group_ids,
        index_sha256=digest,
    )


def _edge_safe_mask(
    scene: ToulouseScene, index: ToulouseLabeledIndex, radius: int
) -> NDArray[np.bool_]:
    safe = np.zeros(len(index), dtype=np.bool_)
    for tile_index, tile in enumerate(scene.tiles):
        selected = index.tile_indices == tile_index
        rows = index.rows[selected]
        columns = index.columns[selected]
        safe[selected] = (
            (rows >= radius)
            & (rows < tile.header.lines - radius)
            & (columns >= radius)
            & (columns < tile.header.samples - radius)
        )
    return safe


def _world_coordinates(
    scene: ToulouseScene, index: ToulouseLabeledIndex
) -> NDArray[np.float64]:
    output = np.empty((len(index), 2), dtype=np.float64)
    for tile_index, tile in enumerate(scene.tiles):
        selected = index.tile_indices == tile_index
        rows = index.rows[selected].astype(np.float64) + 0.5
        columns = index.columns[selected].astype(np.float64) + 0.5
        a, b, c, d, e, f = tile.transform
        output[selected, 0] = a * columns + b * rows + c
        output[selected, 1] = d * columns + e * rows + f
    return output


def _nearest_chebyshev(
    candidates: NDArray[np.float64], others: NDArray[np.float64]
) -> NDArray[np.float64]:
    if candidates.size == 0:
        return np.empty(0, dtype=np.float64)
    if others.size == 0:
        return np.full(candidates.shape[0], np.inf, dtype=np.float64)
    distances, _ = cKDTree(others).query(candidates, k=1, p=np.inf, workers=-1)
    return np.asarray(distances, dtype=np.float64)


def _cross_split_minimum_distances(
    world: NDArray[np.float64], split_indices: Mapping[str, NDArray[np.int64]]
) -> dict[str, float]:
    result: dict[str, float] = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        distances = _nearest_chebyshev(world[split_indices[left]], world[split_indices[right]])
        result[f"{left}_{right}"] = float(distances.min(initial=np.inf))
    return result


def _nested_cross_role_minimum_distances(
    world: NDArray[np.float64], split_indices: Mapping[str, NDArray[np.int64]]
) -> dict[str, float]:
    result: dict[str, float] = {}
    for left, right in (
        ("train", "development"),
        ("train", "confirmation"),
        ("development", "confirmation"),
    ):
        distances = _nearest_chebyshev(
            world[split_indices[left]], world[split_indices[right]]
        )
        result[f"{left}_{right}"] = float(distances.min(initial=np.inf))
    return result


def _index_class_counts(
    class_ids: NDArray[np.uint8], indices: NDArray[np.int64], num_classes: int
) -> dict[int, int]:
    counts = np.bincount(class_ids[indices], minlength=num_classes + 1)
    return {class_id: int(counts[class_id]) for class_id in range(1, num_classes + 1)}


def _validate_sample_indices(values: ArrayLike, size: int) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise TypeError("Toulouse sample indices must be a one-dimensional integer array")
    result = array.astype(np.int64, copy=False)
    if np.any(result < 0) or np.any(result >= size):
        raise IndexError("Toulouse sample index is out of range")
    if np.unique(result).size != result.size:
        raise ValueError("Toulouse sample indices must be unique")
    return result


def _optional_integer(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToulouseFormatError(f"Expected optional numeric integer, received {value!r}")
    integer = int(value)
    if float(integer) != float(value):
        raise ToulouseFormatError(f"Expected integer-valued field, received {value!r}")
    return integer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _center_cache_metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def _required_spatial_chunk_keys(
    rows: NDArray[np.int32],
    columns: NDArray[np.int32],
    *,
    chunk_size: int,
    radius: int,
) -> tuple[tuple[int, int], ...]:
    if rows.shape != columns.shape or rows.ndim != 1 or rows.size == 0:
        raise ToulouseFormatError("Sparse-cache coordinates must be equal nonempty vectors")
    row_low = (rows.astype(np.int64) - radius) // chunk_size
    row_high = (rows.astype(np.int64) + radius) // chunk_size
    column_low = (columns.astype(np.int64) - radius) // chunk_size
    column_high = (columns.astype(np.int64) + radius) // chunk_size
    keys: set[tuple[int, int]] = set()
    for row_values, column_values in (
        (row_low, column_low),
        (row_low, column_high),
        (row_high, column_low),
        (row_high, column_high),
    ):
        keys.update(
            (int(row), int(column))
            for row, column in zip(row_values, column_values, strict=True)
        )
    return tuple(sorted(keys))


def _require_rasterio() -> Any:
    try:
        import rasterio
        import rasterio.features
    except ImportError as error:
        raise RuntimeError(
            "Toulouse ingestion requires the project 'gis' extra (rasterio, pyshp)"
        ) from error
    return rasterio


def _require_pyshp() -> Any:
    try:
        import shapefile
    except ImportError as error:
        raise RuntimeError(
            "Toulouse ingestion requires the project 'gis' extra (rasterio, pyshp)"
        ) from error
    return shapefile
