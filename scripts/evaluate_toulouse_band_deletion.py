#!/usr/bin/env python3
"""Evaluate relevant versus matched-count random band deletion on validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from physem.datasets import (ToulousePatchDataset, load_standardizer, load_toulouse,
    load_toulouse_labeled_index, load_toulouse_official_split,
    load_toulouse_sparse_chunk_cache)
from physem.metrics import classification_report, relevant_band_deletion_gap
from physem.utils.checkpoint import load_checkpoint
from physem.utils.hashing import sha256_file
from scripts.toulouse_model import _build_model, _load_semantic_inputs
from scripts.train_toulouse_stage9 import _apply_ablation_variant, _semantic_arguments


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--split-index", type=int, choices=range(1, 9), default=None)
    parser.add_argument("--device", choices=("cuda:0", "cuda:7"), default="cuda:0")
    parser.add_argument("--random-repeats", type=int, default=30)
    parser.add_argument("--random-seed", type=int, default=93001)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--visual-pca-artifact", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=7)
    parser.add_argument("--split-artifact-root", type=Path,
                        default=Path("data/splits/toulouse/patch_07"))
    args = parser.parse_args()
    if args.random_repeats < 30:
        raise ValueError("E3 requires at least 30 matched-count random repeats")
    if not torch.cuda.is_available():
        raise RuntimeError("Band deletion evaluation requires CUDA")
    device = torch.device(args.device)
    config_path, checkpoint_path = args.config.resolve(), args.checkpoint.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.split_index is not None:
        config["dataset"]["split_index"] = args.split_index
    _apply_ablation_variant(config["model"], "a7")
    if args.visual_pca_artifact is not None:
        artifact = (ROOT / args.visual_pca_artifact).resolve()
        config["model"]["visual_projection"] = {
            "mode": "train_center_pca",
            "artifact": str(artifact.relative_to(ROOT)),
            "components": 64,
        }
    config["dataset"]["patch_size"] = args.patch_size
    config["dataset"]["split_artifact_root"] = str(args.split_artifact_root)
    scene = load_toulouse(ROOT / "data/raw/toulouse/TlseHypDataSet")
    index = load_toulouse_labeled_index(ROOT / "data/processed/toulouse/labeled_index.npz")
    ds = config["dataset"]
    split_dir = ROOT / args.split_artifact_root / f"split_{int(ds['split_index']):02d}"
    split = load_toulouse_official_split(split_dir / "official_split.npz", scene, index)
    standardizer = load_standardizer(split_dir / f"train_{int(ds['shots_per_class']):02d}shot_t1_standardizer.npz")
    semantic = _load_semantic_inputs(config, scene, device)
    if semantic is None:
        raise ValueError("Reviewed semantic knowledge is required")
    model = _build_model(config, scene.band_count, scene.num_classes).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device, restore_rng=False)
    metadata = checkpoint.get("metadata", {})
    if metadata.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Checkpoint/config hash mismatch")
    if metadata.get("official_split_sha256") != split.split_sha256:
        raise ValueError("Checkpoint/split hash mismatch")
    expected_pca = metadata.get("visual_projection", {})
    observed_pca = model.visual_projection_metadata or {}
    if expected_pca.get("artifact_sha256") != observed_pca.get("artifact_sha256"):
        raise ValueError("Checkpoint/PCA artifact hash mismatch")
    if metadata.get("physical_control", "exact") != "exact":
        raise ValueError("Deletion must use a frozen exact-wavelength checkpoint")
    cache = load_toulouse_sparse_chunk_cache(scene, index, ROOT / "data/processed/toulouse/spatial_chunks_64")
    dataset = ToulousePatchDataset(scene, index, split.val_indices, patch_size=split.patch_size,
                                   standardizer=standardizer, spatial_cache=cache)
    try:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=int(ds["num_workers"]), pin_memory=True)
        wavelengths = torch.tensor(scene.wavelength_nm, dtype=torch.float32, device=device)
        knowledge = semantic["knowledge"]
        ranges = knowledge.attribute_ranges_nm.to(device)
        valid = knowledge.sensor_valid_attributes.to(device)
        relevant = (((wavelengths[None, :] >= ranges[:, 0, None]) &
                     (wavelengths[None, :] <= ranges[:, 1, None])) & valid[:, None]).any(0)
        relevant_indices = torch.nonzero(relevant, as_tuple=False).flatten().cpu().numpy()
        rng = np.random.default_rng(args.random_seed)
        random_indices = [np.sort(rng.choice(scene.band_count, len(relevant_indices), replace=False))
                          for _ in range(args.random_repeats)]
        masks = [None, relevant_indices, *random_indices]
        scores = evaluate_masks(model, loader, wavelengths, semantic, masks, scene.num_classes, device)
    finally:
        dataset.close(); cache.close()
    gap = relevant_band_deletion_gap(scores[0], scores[1], scores[2:]).to_dict()
    result = {"status": "passed", "scope": "Toulouse validation-only frozen-checkpoint band deletion",
              "test_set_touched": False, "device": args.device,
              "config": str(config_path.relative_to(ROOT)), "config_sha256": sha256_file(config_path),
              "checkpoint": str(checkpoint_path.relative_to(ROOT)),
              "official_split_sha256": split.split_sha256,
              "split_index": int(ds["split_index"]), "shots_per_class": int(ds["shots_per_class"]),
              "model_seed": metadata.get("model_seed"), "band_count": scene.band_count,
              "relevant_band_count": len(relevant_indices),
              "relevant_band_fraction": len(relevant_indices) / scene.band_count,
              "deletion_value": "zero_after_train-only_standardization",
              "relevant_definition": "union_of_reviewed_sensor-valid_attribute_intervals",
              "random_seed": args.random_seed, "relevant_band_indices": relevant_indices.tolist(),
              "random_band_indices": [x.tolist() for x in random_indices], "macro_f1": gap}
    target = args.report.resolve(); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "test_set_touched", "band_count",
                                             "relevant_band_count", "relevant_band_fraction", "macro_f1")}, indent=2))


@torch.inference_mode()
def evaluate_masks(model, loader, wavelengths, semantic, masks, num_classes, device):
    model.eval(); predictions = [[] for _ in masks]; targets_all = []
    semantic_args = _semantic_arguments("a7", semantic)
    for patches, targets, _ in loader:
        patches = patches.to(device, non_blocking=True)
        for position, indices in enumerate(masks):
            controlled = patches if indices is None else patches.index_fill(1, torch.as_tensor(indices, device=device), 0.0)
            logits = model(controlled, wavelength_mode="exact", wavelengths_nm=wavelengths,
                           semantic_stage="full", **semantic_args).logits
            predictions[position].append(logits.argmax(-1).cpu().numpy())
        targets_all.append(targets.numpy())
    actual = np.concatenate(targets_all)
    return [classification_report(np.concatenate(parts), actual, num_classes=num_classes).macro_f1
            for parts in predictions]


if __name__ == "__main__":
    main()
