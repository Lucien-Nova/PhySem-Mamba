#!/usr/bin/env python3
"""Build safe Toulouse indices, buffered official splits, and K-shot artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from physem.datasets import (
    build_toulouse_center_spectra_cache,
    build_buffered_toulouse_split,
    build_toulouse_labeled_index,
    fit_toulouse_train_only_standardizer,
    load_pinned_toulouse_group_splits,
    load_toulouse,
    load_toulouse_center_spectra_cache,
    load_toulouse_group_splits,
    load_toulouse_labeled_index,
    sample_toulouse_k_shot,
    save_standardizer,
    save_toulouse_group_splits,
    save_toulouse_k_shot,
    save_toulouse_labeled_index,
    save_toulouse_official_split,
)
from physem.utils.hashing import sha256_file, stable_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--split-count",
        type=int,
        default=8,
        help="Prepare the first N official splits (1..8).",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rasterize the shapefile again even when the safe index exists.",
    )
    parser.add_argument(
        "--no-standardizers",
        action="store_true",
        help="Skip K-shot train-only normalization statistics.",
    )
    parser.add_argument(
        "--rebuild-center-cache",
        action="store_true",
        help="Rebuild the compact labeled-center spectral cache.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help=(
            "Override the configured patch and write artifacts below "
            "data/splits/toulouse/patch_XX instead of the legacy tree."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.split_count < 1 or args.split_count > 8:
        raise ValueError("--split-count must be in 1..8")
    if args.patch_size is not None and (
        args.patch_size < 1 or args.patch_size % 2 == 0
    ):
        raise ValueError("--patch-size must be a positive odd integer")
    project_root = args.project_root.resolve()
    config_path = project_root / "configs" / "datasets" / "toulouse.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("stage2"), dict):
        raise TypeError(f"Missing Toulouse stage2 config: {config_path}")
    stage2 = config["stage2"]
    scene = load_toulouse(project_root / config["raw_root"] / "TlseHypDataSet")

    processed_root = project_root / "data" / "processed" / "toulouse"
    split_root = project_root / "data" / "splits" / "toulouse"
    if args.patch_size is not None:
        split_root = split_root / f"patch_{args.patch_size:02d}"
    index_path = processed_root / "labeled_index.npz"
    if index_path.is_file() and not args.rebuild_index:
        print(f"Loading existing Toulouse labeled index: {index_path}", flush=True)
        index = load_toulouse_labeled_index(index_path)
    else:
        print("Rasterizing nine Toulouse GT tiles into a compact center index...", flush=True)
        index = build_toulouse_labeled_index(scene)
        save_toulouse_labeled_index(index, index_path)
        print(f"Saved {len(index):,} labeled centers: {index_path}", flush=True)

    group_split_path = processed_root / "official_group_splits.npz"
    if group_split_path.is_file() and not args.rebuild_index:
        group_splits = load_toulouse_group_splits(group_split_path)
    else:
        print("Converting eight SHA-pinned official split pickles to safe NPZ...", flush=True)
        group_splits = load_pinned_toulouse_group_splits(scene)
        save_toulouse_group_splits(group_splits, group_split_path)

    center_cache_path = processed_root / "labeled_center_spectra_int16.npy"
    center_cache = None
    if not args.no_standardizers:
        if center_cache_path.is_file() and not args.rebuild_center_cache:
            print(f"Loading Toulouse labeled-center cache: {center_cache_path}", flush=True)
            center_cache = load_toulouse_center_spectra_cache(
                scene, index, center_cache_path
            )
        else:
            print(
                "Sequentially building the compact Toulouse labeled-center cache...",
                flush=True,
            )
            build_toulouse_center_spectra_cache(
                scene,
                index,
                center_cache_path,
                progress=lambda message: print(f"  {message}", flush=True),
            )
            center_cache = load_toulouse_center_spectra_cache(
                scene, index, center_cache_path
            )

    patch_size = (
        int(stage2["patch_size"])
        if args.patch_size is None
        else int(args.patch_size)
    )
    shots = tuple(int(value) for value in stage2["shots_per_class"])
    if shots != (5, 10, 20):
        raise ValueError("Toulouse shots_per_class must be [5, 10, 20]")
    seed_offset = int(stage2["shot_seed_offset"])
    records: list[dict[str, Any]] = []
    for split_index in range(1, args.split_count + 1):
        print(f"Buffering and auditing official split {split_index}/8...", flush=True)
        split = build_buffered_toulouse_split(
            scene,
            index,
            group_splits,
            split_index=split_index,
            patch_size=patch_size,
            require_train_all_classes=False,
        )
        split_dir = split_root / f"split_{split_index:02d}"
        split_path = save_toulouse_official_split(
            split, split_dir / "official_split.npz"
        )
        shot_records: list[dict[str, Any]] = []
        missing_train_classes = [
            class_id
            for class_id, count in split.class_counts["train"].items()
            if count == 0
        ]
        if missing_train_classes:
            print(
                f"  official train has no samples for classes "
                f"{missing_train_classes}; K-shot is undefined",
                flush=True,
            )
        else:
            for k in shots:
                seed = seed_offset + split_index * 100 + k
                selection = sample_toulouse_k_shot(index, split, k=k, seed=seed)
                shot_path = save_toulouse_k_shot(
                    selection, split_dir / f"train_{k:02d}shot.npz"
                )
                normalizer_record: dict[str, Any] | None = None
                if not args.no_standardizers:
                    print(
                        f"  fitting split {split_index} {k}-shot "
                        "train-only statistics...",
                        flush=True,
                    )
                    standardizer = fit_toulouse_train_only_standardizer(
                        scene,
                        index,
                        selection.sample_indices,
                        center_spectra_cache=center_cache,
                    )
                    normalizer_path = save_standardizer(
                        standardizer,
                        split_dir / f"train_{k:02d}shot_standardizer.npz",
                    )
                    normalizer_record = {
                        "scope": stage2["normalization_scope"],
                        "sample_count": standardizer.sample_count,
                        "selection_index_sha256": standardizer.training_mask_sha256,
                        "constant_band_indices": list(
                            standardizer.constant_band_indices
                        ),
                        "file": str(normalizer_path.relative_to(project_root)),
                        "file_sha256": sha256_file(normalizer_path),
                    }
                shot_records.append(
                    {
                        "k": k,
                        "seed": seed,
                        "samples": int(selection.sample_indices.size),
                        "selection_sha256": selection.selection_sha256,
                        "file": str(shot_path.relative_to(project_root)),
                        "file_sha256": sha256_file(shot_path),
                        "normalization": normalizer_record,
                    }
                )
        record = {
            "dataset": "toulouse",
            "split_index": split_index,
            "patch_size": split.patch_size,
            "source_assignment_sha256": split.source_assignment_sha256,
            "split_sha256": split.split_sha256,
            "audit_passed": split.audit_passed,
            "minimum_cross_split_chebyshev_m": split.minimum_cross_split_chebyshev_m,
            "eligible_centers": {
                "train": int(split.train_indices.size),
                "pool": int(split.pool_indices.size),
                "val": int(split.val_indices.size),
                "test": int(split.test_indices.size),
            },
            "class_counts": {
                name: {str(key): value for key, value in counts.items()}
                for name, counts in split.class_counts.items()
            },
            "missing_classes": {
                name: [key for key, value in counts.items() if value == 0]
                for name, counts in split.class_counts.items()
            },
            "kshot_status": (
                "ready"
                if not missing_train_classes
                else "undefined_missing_official_train_classes"
            ),
            "shots": shot_records,
            "split_file": str(split_path.relative_to(project_root)),
            "split_file_sha256": sha256_file(split_path),
        }
        audit_path = split_dir / "audit.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        records.append(record)

    tile_summary = [
        {
            "tile_id": tile.tile_id,
            "official_image_id": tile.official_image_id,
            "shape_hwb": list(tile.header.shape_hwb),
            "crs": tile.crs,
        }
        for tile in scene.tiles
    ]
    report = {
        "status": (
            "passed"
            if all(record["kshot_status"] == "ready" for record in records)
            else "official_split_coverage_requires_research_decision"
        ),
        "source_revision": "6fb50c53dc06e0a81dabb77f47cf69844bddf4d1",
        "config": str(config_path.relative_to(project_root)),
        "config_sha256": sha256_file(config_path),
        "tiles": tile_summary,
        "labeled_centers": len(index),
        "labeled_index_sha256": index.index_sha256,
        "labeled_index_file_sha256": sha256_file(index_path),
        "center_spectra_cache": (
            None
            if center_cache is None
            else {
                "file": str(center_cache_path.relative_to(project_root)),
                "file_sha256": sha256_file(center_cache_path),
                "shape": list(center_cache.shape),
                "dtype": str(center_cache.dtype),
            }
        ),
        "source_band_count": int(scene.source_wavelength_nm.size),
        "retained_band_count": scene.band_count,
        "retained_band_indices_0_based": scene.retained_band_indices.tolist(),
        "wavelength_nm_range": [
            float(scene.wavelength_nm[0]),
            float(scene.wavelength_nm[-1]),
        ],
        "wavelength_trust_level": scene.wavelength_trust_level,
        "physical_experiments_enabled": scene.physical_experiments_enabled,
        "official_group_split_table_sha256": group_splits.split_table_sha256,
        "prepared_split_count": len(records),
        "patch_size": patch_size,
        "artifact_layout": (
            "legacy" if args.patch_size is None else "patch_scoped"
        ),
        "all_audits_passed": all(record["audit_passed"] for record in records),
        "kshot_ready_splits": [
            record["split_index"]
            for record in records
            if record["kshot_status"] == "ready"
        ],
        "kshot_undefined_splits": [
            record["split_index"]
            for record in records
            if record["kshot_status"] != "ready"
        ],
        "index_sha256": stable_hash(records),
        "splits": records,
    }
    report_name = (
        "toulouse_stage2_prepare.json"
        if args.patch_size is None
        else f"toulouse_stage2_prepare_patch_{patch_size:02d}.json"
    )
    output = project_root / "outputs" / "logs" / report_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
