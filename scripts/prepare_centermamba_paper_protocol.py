#!/usr/bin/env python3
"""Freeze the explicitly non-spatial CenterMamba paper calibration split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from physem.datasets import (
    create_paper_random_pixel_split,
    fit_train_only_standardizer,
    load_indian_pines,
    load_honghu,
    load_pavia_university,
    load_salinas,
    save_paper_random_pixel_split,
    save_standardizer,
)
from physem.utils.hashing import sha256_file, stable_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    dataset = config["dataset"]
    scene = _load_scene(dataset["name"], PROJECT_ROOT / dataset["root"])
    split = create_paper_random_pixel_split(
        scene.labels,
        seed=int(config["project"]["split_seed"]),
        samples_per_class=int(dataset["samples_per_class"]),
        rare_class_samples=int(dataset["rare_class_samples"]),
    )
    split_path = save_paper_random_pixel_split(split, PROJECT_ROOT / dataset["split"])
    if dataset["normalization_scope"] != "full_scene_paper_compatible":
        raise ValueError("Calibration preparation requires the disclosed full-scene scope")
    full_scene_mask = np.ones(scene.cube.shape[:2], dtype=np.bool_)
    standardizer = fit_train_only_standardizer(scene.cube, full_scene_mask)
    standardizer_path = save_standardizer(
        standardizer, PROJECT_ROOT / dataset["standardizer"]
    )
    record = {
        "status": "prepared",
        "scientific_result": False,
        "protocol": "CenterMamba paper random pixels; no spatial disjointness",
        "test_set_touched": False,
        "dataset": scene.name,
        "shape_hwb": list(scene.shape_hwb),
        "num_classes": scene.num_classes,
        "train_count": split.train_count,
        "test_count": split.test_count,
        "split_seed": split.seed,
        "split_sha256": split.split_sha256,
        "normalization_scope": dataset["normalization_scope"],
        "normalization_sample_count": standardizer.sample_count,
        "normalization_mask_sha256": standardizer.training_mask_sha256,
        "split_path": str(split_path.relative_to(PROJECT_ROOT)),
        "split_file_sha256": sha256_file(split_path),
        "standardizer_path": str(standardizer_path.relative_to(PROJECT_ROOT)),
        "standardizer_file_sha256": sha256_file(standardizer_path),
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_content_sha256": stable_hash(config),
    }
    audit_path = split_path.with_name("preparation_audit.json")
    audit_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2, ensure_ascii=False))


def _load_scene(name: str, root: Path):
    if name == "indian_pines":
        return load_indian_pines(root)
    if name == "pavia_university":
        return load_pavia_university(root)
    if name == "salinas":
        return load_salinas(root)
    if name == "honghu":
        return load_honghu(root)
    raise ValueError(f"Unsupported paper calibration dataset: {name}")


if __name__ == "__main__":
    main()
