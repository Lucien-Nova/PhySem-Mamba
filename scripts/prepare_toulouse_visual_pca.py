#!/usr/bin/env python3
"""Prepare one leakage-safe Toulouse train-center PCA visual projection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from physem.datasets import (
    build_toulouse_t1_train_candidates,
    fit_train_center_pca,
    load_standardizer,
    load_toulouse,
    load_toulouse_center_spectra_cache,
    load_toulouse_labeled_index,
    load_toulouse_official_split,
    load_toulouse_t1_k_shot,
    load_train_center_pca,
    ndarray_sha256,
    save_train_center_pca,
)
from physem.utils.hashing import sha256_file


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-index", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--shots-per-class", type=int, choices=(5, 10, 20), default=10)
    parser.add_argument("--patch-size", type=int, choices=(7, 9, 11, 13, 15), default=7)
    parser.add_argument("--components", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.is_absolute() or ".." in args.output.parts:
        raise ValueError("PCA output must stay inside the project")
    scene = load_toulouse(ROOT / "data/raw/toulouse/TlseHypDataSet")
    index = load_toulouse_labeled_index(
        ROOT / "data/processed/toulouse/labeled_index.npz"
    )
    split_dir = (
        ROOT / "data/splits/toulouse" / f"patch_{args.patch_size:02d}"
        / f"split_{args.split_index:02d}"
    )
    split_path = split_dir / "official_split.npz"
    split = load_toulouse_official_split(split_path, scene, index)
    candidates = build_toulouse_t1_train_candidates(scene, index, split)
    selection_path = split_dir / f"train_{args.shots_per_class:02d}shot_t1.npz"
    selection = load_toulouse_t1_k_shot(selection_path, index, candidates)
    standardizer_path = (
        split_dir
        / f"train_{args.shots_per_class:02d}shot_t1_standardizer.npz"
    )
    standardizer = load_standardizer(standardizer_path)
    center_cache = load_toulouse_center_spectra_cache(
        scene,
        index,
        ROOT / "data/processed/toulouse/labeled_center_spectra_int16.npy",
    )
    standardized_centers = standardizer.transform(
        center_cache[:, selection.sample_indices].T.astype(np.float32)
        / scene.reflectance_scale
    )
    coordinates = np.column_stack((
        index.tile_indices[selection.sample_indices].astype(np.int64),
        selection.sample_indices.astype(np.int64),
    ))
    projection = fit_train_center_pca(
        standardized_centers,
        coordinates,
        n_components=args.components,
    )
    provenance = {
        "status": "passed",
        "scope": "frozen Toulouse K-shot training centers only",
        "dataset": "toulouse",
        "split_index": args.split_index,
        "shots_per_class": args.shots_per_class,
        "patch_size": args.patch_size,
        "test_set_touched": False,
        "official_split_sha256": split.split_sha256,
        "official_split_file_sha256": sha256_file(split_path),
        "candidate_sha256": candidates.candidate_sha256,
        "selection_sha256": selection.selection_sha256,
        "selection_file_sha256": sha256_file(selection_path),
        "standardizer_file_sha256": sha256_file(standardizer_path),
        "standardized_training_centers_sha256": ndarray_sha256(
            standardized_centers
        ),
    }
    target = ROOT / args.output
    status = "created"
    if target.is_file():
        existing, existing_provenance = load_train_center_pca(target)
        expected_provenance = {**provenance, "projection": projection.to_dict()}
        if (
            not np.array_equal(existing.mean, projection.mean)
            or not np.array_equal(existing.components, projection.components)
            or existing_provenance != expected_provenance
        ):
            raise ValueError(
                "Existing PCA artifact differs; refusing to overwrite provenance"
            )
        status = "reused"
    else:
        save_train_center_pca(target, projection, provenance=provenance)
    print(json.dumps({
        "status": status,
        "artifact": str(args.output),
        "artifact_sha256": sha256_file(target),
        "split_index": args.split_index,
        "shots_per_class": args.shots_per_class,
        "patch_size": args.patch_size,
        "components": args.components,
        "test_set_touched": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
