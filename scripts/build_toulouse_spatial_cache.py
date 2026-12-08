#!/usr/bin/env python3
"""Build and smoke-test the sparse 2D Toulouse training cache."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from physem.datasets import (
    build_toulouse_sparse_chunk_cache,
    load_toulouse,
    load_toulouse_center_spectra_cache,
    load_toulouse_labeled_index,
    load_toulouse_sparse_chunk_cache,
)
from physem.utils.hashing import stable_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    scene = load_toulouse(
        PROJECT_ROOT / "data" / "raw" / "toulouse" / "TlseHypDataSet"
    )
    index = load_toulouse_labeled_index(
        PROJECT_ROOT / "data" / "processed" / "toulouse" / "labeled_index.npz"
    )
    root = PROJECT_ROOT / "data" / "processed" / "toulouse" / "spatial_chunks_64"
    started = time.perf_counter()
    metadata_path = build_toulouse_sparse_chunk_cache(
        scene,
        index,
        root,
        chunk_size=64,
        patch_size=15,
        progress=lambda message: print(f"  {message}", flush=True),
    )
    build_seconds = time.perf_counter() - started
    cache = load_toulouse_sparse_chunk_cache(scene, index, root)
    center_cache = load_toulouse_center_spectra_cache(
        scene,
        index,
        PROJECT_ROOT
        / "data"
        / "processed"
        / "toulouse"
        / "labeled_center_spectra_int16.npy",
    )
    safe: list[int] = []
    for sample_index in range(len(index)):
        tile = scene.tiles[int(index.tile_indices[sample_index])]
        row = int(index.rows[sample_index])
        column = int(index.columns[sample_index])
        if 7 <= row < tile.header.lines - 7 and 7 <= column < tile.header.samples - 7:
            safe.append(sample_index)
    rng = np.random.default_rng(31064)
    selected = np.sort(rng.choice(np.asarray(safe), size=32, replace=False))
    read_started = time.perf_counter()
    for sample_index in selected:
        patch = cache.read_patch(index, int(sample_index), patch_size=15)
        if patch.shape != (scene.band_count, 15, 15):
            raise AssertionError(f"Sparse Toulouse patch shape differs: {patch.shape}")
        if not np.array_equal(patch[:, 7, 7], center_cache[:, sample_index]):
            raise AssertionError("Sparse patch center differs from independent center cache")
    read_seconds = time.perf_counter() - read_started
    tile_files = sorted(root.glob("tile_*_chunks.npy"))
    total_bytes = sum(path.stat().st_size for path in tile_files)
    report = {
        "status": "passed",
        "metadata": str(metadata_path.relative_to(PROJECT_ROOT)),
        "metadata_sha256": stable_hash(
            json.loads(metadata_path.read_text(encoding="utf-8"))
        ),
        "chunk_size": cache.chunk_size,
        "patch_size": 2 * cache.patch_radius + 1,
        "tile_file_count": len(tile_files),
        "unique_chunks": sum(len(keys) for keys in cache.chunk_keys),
        "total_bytes": total_bytes,
        "total_gib": total_bytes / 1024**3,
        "build_seconds": build_seconds,
        "smoke_samples": int(selected.size),
        "smoke_read_seconds": read_seconds,
        "smoke_patches_per_second": selected.size / read_seconds,
        "center_cache_exact_match": True,
        "labeled_index_sha256": index.index_sha256,
    }
    output = PROJECT_ROOT / "outputs" / "logs" / "toulouse_spatial_cache.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    cache.close()


if __name__ == "__main__":
    main()
