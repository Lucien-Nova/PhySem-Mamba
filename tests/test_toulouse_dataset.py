"""Toulouse multi-tile split and K-shot invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from physem.datasets import (
    EnviHeader,
    ToulouseGroupSplits,
    ToulouseLabeledIndex,
    ToulouseScene,
    ToulouseSparseChunkCache,
    ToulouseTile,
    build_buffered_toulouse_split,
    build_toulouse_nested_spatial_holdout,
    build_toulouse_t1_train_candidates,
    load_toulouse_nested_k_shot,
    load_toulouse_nested_spatial_holdout,
    sample_toulouse_k_shot,
    sample_toulouse_nested_k_shot,
    sample_toulouse_t1_k_shot,
    save_toulouse_k_shot,
    save_toulouse_nested_spatial_holdout,
)


def _tile(tile_id: str, image_id: int) -> ToulouseTile:
    header = EnviHeader(
        path=Path(f"{tile_id}.hdr"),
        samples=1_000,
        lines=1_000,
        bands=420,
        header_offset=0,
        data_type=2,
        interleave="bsq",
        byte_order=0,
        fields={},
    )
    return ToulouseTile(
        tile_id=tile_id,
        official_image_id=image_id,
        data_path=Path(f"{tile_id}.bsq"),
        header_path=header.path,
        header=header,
        transform=(1.0, 0.0, 300_000.0, 0.0, -1.0, 4_800_000.0),
        crs="EPSG:32631",
    )


def _fixture() -> tuple[ToulouseScene, ToulouseLabeledIndex, ToulouseGroupSplits, int, int]:
    tiles: list[int] = []
    rows: list[int] = []
    columns: list[int] = []
    classes: list[int] = []
    groups: list[int] = []
    assignments: list[int] = []
    group_id = 1
    for class_id in range(1, 33):
        row = 20 * class_id
        for column, assignment in (
            (20, 0),
            (40, 0),
            (80, 1),
            (200, 2),
            (250, 2),
            (400, 3),
        ):
            tiles.append(0)
            rows.append(row)
            columns.append(column)
            classes.append(class_id)
            groups.append(group_id)
            assignments.append(assignment)
            group_id += 1
    close_train = len(rows)
    tiles.append(0)
    rows.append(20)
    columns.append(196)
    classes.append(1)
    groups.append(group_id)
    assignments.append(0)
    group_id += 1
    cross_tile_val = len(rows)
    tiles.append(1)
    rows.append(20)
    columns.append(42)
    classes.append(1)
    groups.append(group_id)
    assignments.append(2)

    tile_array = np.asarray(tiles, dtype=np.uint8)
    row_array = np.asarray(rows, dtype=np.int32)
    column_array = np.asarray(columns, dtype=np.int32)
    class_array = np.asarray(classes, dtype=np.uint8)
    group_array = np.asarray(groups, dtype=np.uint16)
    index = ToulouseLabeledIndex(
        tile_indices=tile_array,
        rows=row_array,
        columns=column_array,
        class_ids=class_array,
        group_ids=group_array,
        index_sha256="synthetic-index",
    )
    assignment_row = np.asarray(assignments, dtype=np.int8)
    group_splits = ToulouseGroupSplits(
        group_ids=group_array.copy(),
        assignments=np.repeat(assignment_row[None, :], 8, axis=0),
        source_sha256=tuple(f"source-{value}" for value in range(8)),
        split_table_sha256="synthetic-splits",
    )
    scene = ToulouseScene(
        root=Path("."),
        tiles=(_tile("a", 1), _tile("b", 2)),
        retained_band_indices=np.arange(310, dtype=np.int64),
        wavelength_nm=np.arange(310, dtype=np.float64) + 400.0,
        fwhm_nm=np.ones(310, dtype=np.float64),
        source_wavelength_nm=np.arange(420, dtype=np.float64) + 400.0,
        source_fwhm_nm=np.ones(420, dtype=np.float64),
        reflectance_scale=10_000.0,
        ground_truth_path=Path("ground_truth.shp"),
        official_split_paths=tuple(Path(f"split_{value}.pkl") for value in range(8)),
    )
    return scene, index, group_splits, close_train, cross_tile_val


def test_world_coordinate_buffer_removes_same_and_cross_tile_overlap() -> None:
    scene, index, group_splits, close_train, cross_tile_val = _fixture()

    split = build_buffered_toulouse_split(
        scene,
        index,
        group_splits,
        split_index=1,
        patch_size=5,
    )

    assert split.audit_passed
    assert close_train not in split.train_indices
    assert cross_tile_val not in split.val_indices
    assert min(split.minimum_cross_split_chebyshev_m.values()) >= 5.0
    assert all(value > 0 for value in split.class_counts["train"].values())
    assert all(value > 0 for value in split.class_counts["val"].values())
    assert all(value > 0 for value in split.class_counts["test"].values())


def test_toulouse_k_shot_uses_only_buffered_official_train() -> None:
    scene, index, group_splits, _, _ = _fixture()
    split = build_buffered_toulouse_split(
        scene,
        index,
        group_splits,
        split_index=1,
        patch_size=5,
    )

    selected = sample_toulouse_k_shot(index, split, k=1, seed=31001)

    assert selected.sample_indices.shape == (32,)
    assert np.isin(selected.sample_indices, split.train_indices).all()
    assert np.array_equal(np.unique(selected.class_ids), np.arange(1, 33))


def test_t1_candidates_add_only_pool_patches_buffered_from_evaluation() -> None:
    scene, index, group_splits, _, _ = _fixture()
    split = build_buffered_toulouse_split(
        scene,
        index,
        group_splits,
        split_index=1,
        patch_size=5,
    )
    candidates = build_toulouse_t1_train_candidates(scene, index, split)
    selected = sample_toulouse_t1_k_shot(
        index,
        candidates,
        k=2,
        seed=31002,
    )
    assert candidates.protocol == "official_train_plus_buffered_pool"
    assert min(candidates.class_counts.values()) >= 2
    assert all(
        distance >= split.patch_size
        for distance in candidates.minimum_candidate_to_eval_chebyshev_m.values()
    )
    assert selected.sample_indices.shape == (64,)
    assert np.isin(split.pool_indices, candidates.sample_indices).all()


def test_nested_spatial_holdout_is_custom_hashed_and_patch_disjoint(tmp_path) -> None:
    scene, index, group_splits, close_train, _ = _fixture()
    positions = np.searchsorted(group_splits.group_ids, index.group_ids)
    source_roles = group_splits.assignments[0, positions]
    eligible = np.isin(source_roles, (0, 1))
    world_x = 300_000.0 + index.columns[eligible].astype(np.float64) + 0.5
    world_y = 4_800_000.0 - index.rows[eligible].astype(np.float64) - 0.5
    grid = np.floor(np.column_stack((world_x, world_y)) / 20.0).astype(np.int64)
    columns = index.columns[eligible]
    role_by_cell: dict[tuple[int, int], int] = {}
    for cell, column in zip(grid, columns, strict=True):
        role = {20: 0, 40: 1, 80: 2, 196: 0}[int(column)]
        key = (int(cell[0]), int(cell[1]))
        assert key not in role_by_cell or role_by_cell[key] == role
        role_by_cell[key] = role
    cells = sorted(role_by_cell)
    holdout = build_toulouse_nested_spatial_holdout(
        scene,
        index,
        group_splits,
        source_split_index=1,
        patch_size=5,
        block_size_m=20,
        grid_offset_m=(0, 0),
        guard_m=0,
        cell_x=np.asarray([cell[0] for cell in cells], dtype=np.int64),
        cell_y=np.asarray([cell[1] for cell in cells], dtype=np.int64),
        cell_roles=np.asarray([role_by_cell[cell] for cell in cells], dtype=np.int8),
    )

    assert holdout.protocol == "custom_nested_spatial_block_train_pool_v1"
    assert holdout.audit_passed
    assert close_train in holdout.train_indices
    assert min(holdout.minimum_cross_role_chebyshev_m.values()) >= 5.0
    assert all(min(counts.values()) >= 1 for counts in holdout.class_counts.values())

    holdout_path = save_toulouse_nested_spatial_holdout(
        holdout, tmp_path / "nested_holdout.npz"
    )
    verified = load_toulouse_nested_spatial_holdout(
        holdout_path, scene, index, group_splits
    )
    assert verified.holdout_sha256 == holdout.holdout_sha256

    selection = sample_toulouse_nested_k_shot(index, verified, k=1, seed=82001)
    selection_path = save_toulouse_k_shot(selection, tmp_path / "train_01shot.npz")
    loaded = load_toulouse_nested_k_shot(selection_path, index, verified)
    assert loaded.selection_sha256 == selection.selection_sha256
    assert np.isin(loaded.sample_indices, verified.train_indices).all()


def test_sparse_chunk_cache_reassembles_a_cross_chunk_patch() -> None:
    index = ToulouseLabeledIndex(
        tile_indices=np.asarray([0], dtype=np.uint8),
        rows=np.asarray([15], dtype=np.int32),
        columns=np.asarray([15], dtype=np.int32),
        class_ids=np.asarray([1], dtype=np.uint8),
        group_ids=np.asarray([1], dtype=np.uint16),
        index_sha256="one-sample",
    )
    keys = ((0, 0), (0, 1), (1, 0), (1, 1))
    chunks = np.empty((2, 4, 16, 16), dtype=np.int16)
    for chunk_index, (chunk_row, chunk_column) in enumerate(keys):
        for local_row in range(16):
            for local_column in range(16):
                global_row = chunk_row * 16 + local_row
                global_column = chunk_column * 16 + local_column
                chunks[0, chunk_index, local_row, local_column] = (
                    global_row * 32 + global_column
                )
                chunks[1, chunk_index, local_row, local_column] = (
                    10_000 + global_row * 32 + global_column
                )
    cache = ToulouseSparseChunkCache(
        root=Path("."),
        chunk_size=16,
        patch_radius=2,
        labeled_index_sha256=index.index_sha256,
        retained_band_indices_sha256="bands",
        tile_arrays=(chunks,),
        chunk_keys=(keys,),
        _lookups=({key: position for position, key in enumerate(keys)},),
    )

    patch = cache.read_patch(index, 0, patch_size=5)

    rows = np.arange(13, 18)[:, None]
    columns = np.arange(13, 18)[None, :]
    expected = rows * 32 + columns
    assert np.array_equal(patch[0], expected)
    assert np.array_equal(patch[1], expected + 10_000)

    smaller = cache.read_patch(index, 0, patch_size=3)
    smaller_rows = np.arange(14, 17)[:, None]
    smaller_columns = np.arange(14, 17)[None, :]
    smaller_expected = smaller_rows * 32 + smaller_columns
    assert np.array_equal(smaller[0], smaller_expected)
    assert np.array_equal(smaller[1], smaller_expected + 10_000)

    with pytest.raises(ValueError, match="up to 5"):
        cache.read_patch(index, 0, patch_size=7)
