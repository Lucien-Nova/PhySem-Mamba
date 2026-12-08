#!/usr/bin/env python3
"""Audit inference-time physical-control sensitivity of one frozen exact model."""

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
from physem.metrics import classification_report
from physem.utils.checkpoint import load_checkpoint
from physem.utils.hashing import sha256_file
from scripts.toulouse_model import _build_model, _load_semantic_inputs
from scripts.train_toulouse_stage9 import (_apply_ablation_variant, _physical_control_arguments,
                                   _semantic_arguments)


ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("exact", "index_only", "shuffled", "attribute_swapped",
            "attribute_dissimilar", "wrong_interval")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cuda:7"), default="cuda:0")
    parser.add_argument("--split-index", type=int, choices=range(1, 9), default=None)
    parser.add_argument("--visual-pca-artifact", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=7)
    parser.add_argument("--split-artifact-root", type=Path,
                        default=Path("data/splits/toulouse/patch_07"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--agss-eta", type=float, default=None,
                        help="Mechanism-diagnostic override; never a formal result.")
    parser.add_argument("--agss-gamma", type=float, default=None,
                        help="Mechanism-diagnostic AGSS support sharpness.")
    parser.add_argument(
        "--agss-feature-scale",
        type=float,
        default=None,
        help="Mechanism-diagnostic AGSS token-contrast scale in [0,1].",
    )
    parser.add_argument(
        "--semantic-fusion-mode",
        choices=(
            "fixed",
            "zero_init_residual",
            "normalized_fixed",
            "normalized_detached",
        ),
        default=None,
        help="Match the semantic fusion mode used to create the checkpoint.",
    )
    parser.add_argument("--fusion-alpha", type=float, default=None,
                        help="Match fixed semantic fusion alpha in [0,1].")
    parser.add_argument(
        "--semantic-temperature",
        type=float,
        default=None,
        help="Match the prototype-logit temperature used for the checkpoint.",
    )
    parser.add_argument(
        "--disable-agss",
        action="store_true",
        help="Evaluate the same checkpoint with AGSS disabled (No-AGSS control).",
    )
    parser.add_argument(
        "--disable-band-position",
        action="store_true",
        help="Match a checkpoint trained without the learned band-position path.",
    )
    parser.add_argument("--enable-class-evidence-fusion", action="store_true")
    parser.add_argument(
        "--index-support-mode", choices=("exact", "uniform_proxy"), default=None
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Checkpoint sensitivity evaluation requires CUDA")
    device = torch.device(args.device)
    config_path, checkpoint_path = args.config.resolve(), args.checkpoint.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    index_support_mode = args.index_support_mode or config["model"].get(
        "index_support_mode", "exact"
    )
    if args.split_index is not None:
        config["dataset"]["split_index"] = args.split_index
    _apply_ablation_variant(config["model"], "a7")
    if args.agss_eta is not None:
        if args.agss_eta < 0:
            raise ValueError("--agss-eta must be non-negative")
        config["model"]["agss_eta"] = args.agss_eta
    if args.agss_gamma is not None:
        if args.agss_gamma < 0.0:
            raise ValueError("--agss-gamma must be non-negative")
        config["model"]["agss_gamma"] = args.agss_gamma
    if args.agss_feature_scale is not None:
        if not 0.0 <= args.agss_feature_scale <= 1.0:
            raise ValueError("--agss-feature-scale must lie in [0,1]")
        config["model"]["agss_feature_scale"] = args.agss_feature_scale
    if args.semantic_fusion_mode is not None:
        config["model"]["semantic_fusion_mode"] = args.semantic_fusion_mode
    if args.fusion_alpha is not None:
        if not 0.0 <= args.fusion_alpha <= 1.0:
            raise ValueError("--fusion-alpha must lie in [0,1]")
        config["model"]["fusion_alpha"] = args.fusion_alpha
    if args.semantic_temperature is not None:
        if args.semantic_temperature <= 0.0:
            raise ValueError("--semantic-temperature must be positive")
        config["model"]["semantic_temperature"] = args.semantic_temperature
    if args.disable_agss:
        config["model"]["enable_agss"] = False
    if args.disable_band_position:
        config["model"]["use_band_position"] = False
    if args.enable_class_evidence_fusion:
        config["model"]["enable_class_evidence_fusion"] = True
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
    standardizer = load_standardizer(
        split_dir / f"train_{int(ds['shots_per_class']):02d}shot_t1_standardizer.npz")
    semantic = _load_semantic_inputs(config, scene, device)
    if semantic is None:
        raise ValueError("Reviewed semantic inputs are required")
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
        raise ValueError("Sensitivity audit requires an exact-control checkpoint")
    cache = load_toulouse_sparse_chunk_cache(
        scene, index, ROOT / "data/processed/toulouse/spatial_chunks_64")
    dataset = ToulousePatchDataset(scene, index, split.val_indices,
                                   patch_size=split.patch_size, standardizer=standardizer,
                                   spatial_cache=cache)
    try:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=int(ds["num_workers"]), pin_memory=True)
        wavelengths = torch.tensor(scene.wavelength_nm, dtype=torch.float32, device=device)
        predictions = evaluate(
            model, loader, wavelengths, semantic, device,
            index_support_mode=index_support_mode,
        )
    finally:
        dataset.close(); cache.close()
    actual = predictions.pop("targets")
    exact = predictions["exact"]
    results = {}
    for control in CONTROLS:
        predicted = predictions[control]
        metrics = classification_report(predicted, actual, num_classes=scene.num_classes)
        results[control] = {
            "macro_f1": metrics.macro_f1, "overall_accuracy": metrics.overall_accuracy,
            "average_accuracy": metrics.average_accuracy, "kappa": metrics.kappa,
            "per_class_accuracy": list(metrics.per_class_accuracy),
            "per_class_f1": list(metrics.per_class_f1),
            "confusion_matrix": metrics.confusion_matrix.tolist(),
            "prediction_flip_rate_vs_exact": float(np.mean(predicted != exact)),
        }
    baseline = results["exact"]["macro_f1"]
    for control in CONTROLS[1:]:
        results[control]["macro_f1_exact_minus_control"] = baseline - results[control]["macro_f1"]
    result = {"status": "passed", "scope": "Frozen exact checkpoint; validation only",
              "test_set_touched": False, "device": args.device,
              "config": str(config_path.relative_to(ROOT)), "config_sha256": sha256_file(config_path),
              "checkpoint": str(checkpoint_path.relative_to(ROOT)),
              "split_index": int(ds["split_index"]), "shots_per_class": int(ds["shots_per_class"]),
              "model_seed": metadata.get("model_seed"), "sample_count": len(actual),
              "mechanism_diagnostic_agss_eta": float(config["model"].get("agss_eta", 0.2)),
              "mechanism_diagnostic_agss_gamma": float(
                  config["model"].get("agss_gamma", 1.0)
              ),
              "mechanism_diagnostic_agss_feature_scale": float(
                  config["model"].get("agss_feature_scale", 0.0)
              ),
              "mechanism_diagnostic_class_evidence_fusion": bool(
                  config["model"].get("enable_class_evidence_fusion", False)),
              "mechanism_diagnostic_disable_agss": bool(args.disable_agss),
              "mechanism_diagnostic_disable_band_position": bool(
                  args.disable_band_position
              ),
              "scientific_result": False,
              "index_support_mode": index_support_mode,
              "controls": results}
    target = args.report.resolve(); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


@torch.inference_mode()
def evaluate(
    model, loader, wavelengths, semantic, device, *, index_support_mode="exact"
):
    model.eval(); predictions = {control: [] for control in CONTROLS}; targets_all = []
    for patches, targets, _ in loader:
        patches = patches.to(device, non_blocking=True)
        for control in CONTROLS:
            arguments = _physical_control_arguments(
                control, wavelengths, semantic, device,
                index_support_mode=index_support_mode,
            )
            output = model(patches, **arguments["spectral"], semantic_stage="full",
                           **_semantic_arguments("a7", arguments["semantic"]))
            predictions[control].append(output.logits.argmax(-1).cpu().numpy())
        targets_all.append(targets.numpy())
    return {**{control: np.concatenate(parts) for control, parts in predictions.items()},
            "targets": np.concatenate(targets_all)}


if __name__ == "__main__":
    main()
