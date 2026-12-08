#!/usr/bin/env python3
"""Prepare all eight audited Toulouse T1 K-shot selections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from physem.datasets import (
    build_toulouse_t1_train_candidates,
    fit_toulouse_train_only_standardizer,
    load_toulouse,
    load_toulouse_center_spectra_cache,
    load_toulouse_labeled_index,
    load_toulouse_official_split,
    load_toulouse_t1_k_shot,
    sample_toulouse_t1_k_shot,
    save_standardizer,
    save_toulouse_k_shot,
)
from physem.utils.hashing import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets" / "toulouse.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="Read/write the patch-scoped Toulouse split tree patch_XX.",
    )
    parser.add_argument(
        "--split-count",
        type=int,
        default=8,
        help="Prepare the first N official splits (1..8).",
    )
    return parser.parse_args()


def main() -> None:
    """Build non-overwriting T1 artifacts and an auditable global report."""
    args = parse_args()
    if args.patch_size is not None and (
        args.patch_size < 1 or args.patch_size % 2 == 0
    ):
        raise ValueError("--patch-size must be a positive odd integer")
    if args.split_count < 1 or args.split_count > 8:
        raise ValueError("--split-count must be in 1..8")
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    _validate_config(config)
    protocol = config["t1_protocol"]
    scene = load_toulouse(
        PROJECT_ROOT / config["raw_root"] / "TlseHypDataSet"
    )
    processed_root = PROJECT_ROOT / "data" / "processed" / "toulouse"
    split_root = PROJECT_ROOT / "data" / "splits" / "toulouse"
    if args.patch_size is not None:
        split_root = split_root / f"patch_{args.patch_size:02d}"
    index = load_toulouse_labeled_index(processed_root / "labeled_index.npz")
    center_cache_path = processed_root / "labeled_center_spectra_int16.npy"
    center_cache = load_toulouse_center_spectra_cache(
        scene, index, center_cache_path
    )
    shots = tuple(int(value) for value in protocol["shots_per_class"])
    seed_offset = int(protocol["shot_seed_offset"])
    split_records: list[dict[str, Any]] = []
    for split_index in range(1, args.split_count + 1):
        split_dir = split_root / f"split_{split_index:02d}"
        split = load_toulouse_official_split(
            split_dir / "official_split.npz", scene, index
        )
        if args.patch_size is not None and split.patch_size != args.patch_size:
            raise ValueError(
                f"Toulouse split {split_index} has patch_size={split.patch_size}, "
                f"expected {args.patch_size}"
            )
        candidates = build_toulouse_t1_train_candidates(scene, index, split)
        missing = [
            class_id
            for class_id, count in candidates.class_counts.items()
            if count < max(shots)
        ]
        if missing:
            raise RuntimeError(
                f"T1 split {split_index} lacks {max(shots)} candidates for {missing}"
            )
        safe_pool_count = int(
            np.setdiff1d(candidates.sample_indices, split.train_indices).size
        )
        shot_records: list[dict[str, Any]] = []
        for k in shots:
            seed = seed_offset + split_index * 100 + k
            selection = sample_toulouse_t1_k_shot(
                index, candidates, k=k, seed=seed
            )
            selection_path = save_toulouse_k_shot(
                selection, split_dir / f"train_{k:02d}shot_t1.npz"
            )
            verified = load_toulouse_t1_k_shot(
                selection_path, index, candidates
            )
            standardizer = fit_toulouse_train_only_standardizer(
                scene,
                index,
                verified.sample_indices,
                center_spectra_cache=center_cache,
            )
            standardizer_path = save_standardizer(
                standardizer,
                split_dir / f"train_{k:02d}shot_t1_standardizer.npz",
            )
            selected_from_pool = int(
                np.isin(verified.sample_indices, split.pool_indices).sum()
            )
            shot_records.append(
                {
                    "k": k,
                    "seed": seed,
                    "samples": int(verified.sample_indices.size),
                    "selected_from_official_train": int(
                        verified.sample_indices.size - selected_from_pool
                    ),
                    "selected_from_buffered_pool": selected_from_pool,
                    "selection_sha256": verified.selection_sha256,
                    "selection_file": str(selection_path.relative_to(PROJECT_ROOT)),
                    "selection_file_sha256": sha256_file(selection_path),
                    "normalization_scope": protocol["normalization_scope"],
                    "normalization_sample_count": standardizer.sample_count,
                    "standardizer_file": str(
                        standardizer_path.relative_to(PROJECT_ROOT)
                    ),
                    "standardizer_file_sha256": sha256_file(standardizer_path),
                }
            )
        record = {
            "dataset": "toulouse",
            "split_index": split_index,
            "patch_size": split.patch_size,
            "protocol": candidates.protocol,
            "official_split_sha256": split.split_sha256,
            "candidate_sha256": candidates.candidate_sha256,
            "official_train_centers": int(split.train_indices.size),
            "official_pool_centers": int(split.pool_indices.size),
            "buffered_pool_candidates": safe_pool_count,
            "total_t1_candidates": int(candidates.sample_indices.size),
            "minimum_candidate_to_eval_chebyshev_m": (
                candidates.minimum_candidate_to_eval_chebyshev_m
            ),
            "minimum_candidates_per_class": min(candidates.class_counts.values()),
            "candidate_class_counts": {
                str(key): value for key, value in candidates.class_counts.items()
            },
            "shots": shot_records,
        }
        audit_path = split_dir / "t1_audit.json"
        audit_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        record["audit_file"] = str(audit_path.relative_to(PROJECT_ROOT))
        record["audit_file_sha256"] = sha256_file(audit_path)
        split_records.append(record)
        print(
            f"T1 split {split_index}/8: {candidates.sample_indices.size:,} candidates, "
            f"min/class={min(candidates.class_counts.values())}",
            flush=True,
        )

    report = {
        "status": "passed",
        "dataset": "toulouse",
        "protocol": protocol["name"],
        "official_splits_preserved": True,
        "evaluation_sets_unchanged": True,
        "pool_is_patch_buffered_before_training_use": True,
        "split_count": len(split_records),
        "patch_size": split_records[0]["patch_size"],
        "artifact_layout": (
            "legacy" if args.patch_size is None else "patch_scoped"
        ),
        "shots_per_class": list(shots),
        "config": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256_file(CONFIG_PATH),
        "labeled_index_sha256": index.index_sha256,
        "center_cache_file_sha256": sha256_file(center_cache_path),
        "splits": split_records,
    }
    report_path = PROJECT_ROOT / protocol["report"]
    if args.patch_size is not None:
        report_path = report_path.with_name(
            f"{report_path.stem}_patch_{args.patch_size:02d}{report_path.suffix}"
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "passed", "report": str(report_path)}, indent=2))


def _validate_config(config: Any) -> None:
    if not isinstance(config, dict) or not isinstance(config.get("t1_protocol"), dict):
        raise TypeError("Toulouse config lacks t1_protocol")
    protocol = config["t1_protocol"]
    if protocol.get("name") != "official_train_plus_buffered_pool":
        raise ValueError("Unsupported Toulouse T1 protocol")
    if tuple(protocol.get("shots_per_class", ())) != (5, 10, 20):
        raise ValueError("Toulouse T1 shots_per_class must be [5, 10, 20]")


if __name__ == "__main__":
    main()
