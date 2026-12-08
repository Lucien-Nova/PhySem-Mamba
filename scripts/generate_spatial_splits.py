#!/usr/bin/env python3
"""Generate frozen Stage 2 splits, K-shot indices, audits, and figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import yaml

from physem.datasets import (
    HyperspectralScene,
    RegionSplit,
    create_regular_block_split,
    fit_train_only_standardizer,
    load_honghu,
    load_indian_pines,
    load_pavia_university,
    load_salinas,
    sample_k_shot,
    save_k_shot,
    save_region_split,
    save_standardizer,
)
from physem.utils.hashing import sha256_file, stable_hash


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse the dataset selector and project root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("indian_pines", "pavia_university", "salinas", "honghu", "all"),
        default="all",
        help="Dataset whose five Stage 2 splits should be generated.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root containing configs/ and data/.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        action="append",
        dest="patch_sizes",
        help=(
            "Generate a patch-specific artifact tree (repeatable). Without this "
            "option, preserve the legacy config-defined output path."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Generate every requested dataset artifact and fail on any audit error."""
    args = parse_args()
    root = args.project_root.resolve()
    names = (
        ("indian_pines", "pavia_university", "salinas", "honghu")
        if args.dataset == "all" else (args.dataset,)
    )
    patch_sizes = args.patch_sizes or [None]
    explicit = args.patch_sizes is not None
    if explicit:
        if len(patch_sizes) != len(set(patch_sizes)):
            raise ValueError("--patch-size values must be unique")
        if any(size < 1 or size % 2 == 0 for size in patch_sizes):
            raise ValueError("--patch-size values must be positive odd integers")
    summaries = [
        generate_dataset(name, root, patch_size=patch_size, patch_scoped=explicit)
        for name in names
        for patch_size in patch_sizes
    ]
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


def generate_dataset(
    name: str,
    project_root: Path,
    *,
    patch_size: int | None = None,
    patch_scoped: bool = False,
) -> dict[str, Any]:
    """Generate all configured splits for one real scene."""
    config_path = project_root / "configs" / "datasets" / f"{name}.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("stage2"), dict):
        raise TypeError(f"Missing stage2 configuration mapping: {config_path}")
    stage2 = config["stage2"]
    if name == "salinas":
        scene = load_salinas(project_root / config["raw_root"])
    elif name == "honghu":
        scene = load_honghu(project_root / config["raw_root"])
    elif name == "indian_pines":
        scene = load_indian_pines(project_root / config["raw_root"])
    elif name == "pavia_university":
        scene = load_pavia_university(project_root / config["raw_root"])
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    split_seeds = tuple(int(value) for value in stage2["split_seeds"])
    if len(split_seeds) != 5 or len(set(split_seeds)) != 5:
        raise ValueError(f"{name} must configure exactly five unique split seeds")
    shots = tuple(int(value) for value in stage2["shots_per_class"])
    expected_shots = tuple(int(value) for value in stage2["expected_shots_per_class"])
    if shots != expected_shots:
        raise ValueError(
            f"{name} shots_per_class must be {list(expected_shots)}"
        )

    effective_patch_size = (
        int(stage2["patch_size"]) if patch_size is None else int(patch_size)
    )
    if effective_patch_size < 1 or effective_patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    dataset_output = project_root / "data" / "splits" / name
    if patch_scoped:
        dataset_output = dataset_output / f"patch_{effective_patch_size:02d}"
    dataset_output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for split_index, split_seed in enumerate(split_seeds, start=1):
        split = create_regular_block_split(
            scene.labels,
            seed=split_seed,
            patch_size=effective_patch_size,
            block_size=int(stage2["block_size"]),
            fractions=tuple(float(value) for value in stage2["fractions"]),
            min_train_per_class=int(stage2["min_train_per_class"]),
            min_eval_per_class=int(stage2["min_eval_per_class"]),
            max_attempts=int(stage2["max_attempts"]),
        )
        if not split.audit.passed:
            raise AssertionError(f"Split audit failed unexpectedly for {name} {split_index}")
        split_dir = dataset_output / f"split_{split_index:02d}"
        split_path = save_region_split(split, split_dir / "region_split.npz")
        standardizer = fit_train_only_standardizer(scene.cube, split.train_mask)
        if standardizer.training_mask_sha256 == "":
            raise AssertionError("Training-mask provenance hash must not be empty")
        normalizer_path = save_standardizer(
            standardizer, split_dir / "train_only_standardizer.npz"
        )
        figure_path = split_dir / "spatial_split.png"
        _save_split_figure(scene, split.ownership, split, figure_path)

        shot_records: list[dict[str, Any]] = []
        for k in shots:
            shot_seed = int(stage2["shot_seed_offset"]) + split_seed + k
            selection = sample_k_shot(
                scene.labels,
                split.train_mask,
                k=k,
                seed=shot_seed,
            )
            shot_path = save_k_shot(selection, split_dir / f"train_{k:02d}shot.npz")
            shot_records.append(
                {
                    "k": k,
                    "seed": shot_seed,
                    "selection_sha256": selection.selection_sha256,
                    "coordinates": int(selection.coordinates.shape[0]),
                    "file": str(shot_path.relative_to(project_root)),
                    "file_sha256": sha256_file(shot_path),
                }
            )

        record: dict[str, Any] = {
            "dataset": scene.name,
            "split_index": split_index,
            "split_seed": split_seed,
            "split_search_attempt": split.attempt,
            "split_sha256": split.split_sha256,
            "scene_shape_hwb": list(scene.shape_hwb),
            "num_classes": scene.num_classes,
            "wavelength_trust_level": scene.wavelength_trust_level,
            "physical_experiments_enabled": scene.physical_experiments_enabled,
            "configuration": {
                "patch_size": split.patch_size,
                "block_size": split.block_size,
                "fractions": list(split.fractions),
            },
            "audit": split.audit.to_dict(),
            "normalization": {
                "training_pixels": standardizer.sample_count,
                "training_mask_sha256": standardizer.training_mask_sha256,
                "constant_band_indices": list(standardizer.constant_band_indices),
                "file": str(normalizer_path.relative_to(project_root)),
                "file_sha256": sha256_file(normalizer_path),
            },
            "shots": shot_records,
            "files": {
                "split": str(split_path.relative_to(project_root)),
                "split_file_sha256": sha256_file(split_path),
                "figure": str(figure_path.relative_to(project_root)),
                "figure_file_sha256": sha256_file(figure_path),
            },
        }
        audit_path = split_dir / "audit.json"
        audit_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        records.append(record)

    index_payload = {
        "dataset": scene.name,
        "patch_size": effective_patch_size,
        "artifact_layout": "patch_scoped" if patch_scoped else "legacy",
        "config": str(config_path.relative_to(project_root)),
        "config_sha256": sha256_file(config_path),
        "split_count": len(records),
        "split_hashes": [record["split_sha256"] for record in records],
        "index_sha256": stable_hash(records),
        "splits": [
            {
                "index": record["split_index"],
                "seed": record["split_seed"],
                "hash": record["split_sha256"],
                "audit": str(
                    (
                        dataset_output
                        / f"split_{record['split_index']:02d}"
                        / "audit.json"
                    ).relative_to(project_root)
                ),
            }
            for record in records
        ],
    }
    index_path = dataset_output / "index.json"
    index_path.write_text(
        json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": scene.name,
        "patch_size": effective_patch_size,
        "artifact_layout": "patch_scoped" if patch_scoped else "legacy",
        "split_count": len(records),
        "all_audits_passed": all(record["audit"]["passed"] for record in records),
        "index": str(index_path.relative_to(project_root)),
        "index_sha256": index_payload["index_sha256"],
    }


def _save_split_figure(
    scene: HyperspectralScene,
    ownership: np.ndarray,
    split: RegionSplit,
    path: Path,
) -> None:
    """Save ground truth, block ownership, and buffered candidate centers."""
    center_map = np.zeros(scene.labels.shape, dtype=np.uint8)
    center_map[split.train_mask] = 1
    center_map[split.val_mask] = 2
    center_map[split.test_mask] = 3
    ownership_cmap = ListedColormap(["#d73027", "#4575b4", "#1a9850"])
    center_cmap = ListedColormap(["#111111", "#d73027", "#4575b4", "#1a9850"])
    figure, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    axes[0].imshow(scene.labels, interpolation="nearest", cmap="nipy_spectral")
    axes[0].set_title("Ground truth (0 = background)")
    axes[1].imshow(ownership - 1, interpolation="nearest", cmap=ownership_cmap, vmin=0, vmax=2)
    axes[1].set_title("Regular-block ownership")
    axes[2].imshow(center_map, interpolation="nearest", cmap=center_cmap, vmin=0, vmax=3)
    axes[2].set_title(f"Eligible centers after {split.patch_size}×{split.patch_size} buffer")
    for axis in axes:
        axis.set_axis_off()
    figure.suptitle(
        f"{scene.name} split seed {split.seed} | hash {split.split_sha256[:12]}",
        fontsize=12,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
