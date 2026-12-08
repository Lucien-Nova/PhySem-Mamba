#!/usr/bin/env python3
"""Formal validation-only HongHu T14 family-compatible trainer."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from physem.datasets import (
    HyperspectralPatchDataset,
    load_honghu,
    load_k_shot,
    load_region_split,
    load_standardizer,
    ndarray_sha256,
)
from physem.metrics import boundary_classification_report, classification_report
from physem.models import (
    FamilyCompatibleMultiscaleAdapter,
    HONGHU_T14_VARIANTS,
    SCALE_BRANCH_MASKS,
)
from physem.utils.hashing import sha256_file, stable_hash
from physem.utils.reproducibility import seed_everything
from scripts.honghu_validation import (
    balanced_validation_coordinates,
    validation_boundary_mask,
)
from scripts.toulouse_model import _build_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/experiments/honghu_t14_family_boundary_patch15.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variant", choices=HONGHU_T14_VARIANTS, required=True)
    parser.add_argument("--split-index", type=int, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--prediction-artifact", type=Path, default=None)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--overwrite-partial", action="store_true",
        help="Replace artifacts only for a unit whose complete report is absent.",
    )
    args = parser.parse_args()

    config_path = _project_file(args.config)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = effective_config(base, args.variant, args.split_index, args.model_seed)
    validate_config(config, args.variant)
    paths = output_paths(config, args)
    context = reconstruct_data(config)
    gradient = image_edge_targets(context["train_dataset"], config)
    audit = {
        "status": "passed_honghu_t14_formal_input_audit",
        "variant": args.variant,
        "split_index": args.split_index,
        "model_seed": args.model_seed,
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256_file(config_path),
        "effective_config_sha256": stable_hash(config),
        "split_sha256": context["split"].split_sha256,
        "selection_sha256": context["selection"].selection_sha256,
        "family_supervision_sha256": context["supervision_sha256"],
        "validation_coordinates_sha256": ndarray_sha256(context["val_coordinates"]),
        "validation_boundary_mask_sha256": ndarray_sha256(context["boundary_mask"]),
        "image_gradient_scores_sha256": ndarray_sha256(gradient["scores"]),
        "image_edge_targets_sha256": ndarray_sha256(gradient["targets"]),
        "image_edge_threshold": gradient["threshold"],
        "test_set_touched": False,
        "test_coordinates_loaded_into_dataset": False,
        "fine_class_semantic_fusion": False,
        "fine_class_semantic_boundary_router": False,
    }
    if args.audit_only:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return
    if paths["report"].exists():
        raise FileExistsError(f"Refusing to overwrite completed T14 report: {paths['report']}")
    if not args.overwrite_partial:
        for key in ("checkpoint", "predictions"):
            if paths[key].exists():
                raise FileExistsError(
                    f"Partial T14 artifact requires --overwrite-partial: {paths[key]}"
                )

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Formal HongHu T14 training requires CUDA")
    started = time.monotonic()
    seed_everything(args.model_seed, deterministic=True)
    base_model = _build_model(
        config, context["scene"].shape_hwb[-1], context["scene"].num_classes
    ).to(device)
    adapter = None
    if args.variant in {"bv", "bg", "be"}:
        adapter = FamilyCompatibleMultiscaleAdapter(
            variant=args.variant,
            feature_dim=int(config["model"]["d_model"]),
            num_classes=context["scene"].num_classes,
            physical_group_count=4,
            hidden_dim=int(config["model"]["psb_hidden_dim"]),
        ).to(device)
    module = nn.ModuleDict({"base": base_model})
    if adapter is not None:
        module["adapter"] = adapter
    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=float(config["optimization"]["learning_rate"]),
        weight_decay=float(config["optimization"]["weight_decay"]),
        foreach=False,
        fused=False,
    )
    wavelengths = torch.tensor(
        context["scene"].wavelength_nm, dtype=torch.float32, device=device
    )
    losses = train(
        module, optimizer, context, gradient, config, args.variant, wavelengths, device
    )
    evaluation = evaluate(
        module, context, config, args.variant, wavelengths, device
    )

    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": module.state_dict(),
        "variant": args.variant,
        "model_seed": args.model_seed,
        "split_sha256": context["split"].split_sha256,
        "selection_sha256": context["selection"].selection_sha256,
        "config_sha256": sha256_file(config_path),
        "effective_config_sha256": stable_hash(config),
        "branch_mask": config["model"]["visual_context_branch_mask"],
    }, paths["checkpoint"])
    np.savez_compressed(
        paths["predictions"],
        predictions=evaluation["predictions"],
        targets=evaluation["targets"],
        coordinates=evaluation["coordinates"],
        boundary_mask=context["boundary_mask"],
        scale_weights=evaluation["scale_weights"],
    )
    parameter_count = sum(parameter.numel() for parameter in module.parameters())
    trainable_count = sum(
        parameter.numel() for parameter in module.parameters() if parameter.requires_grad
    )
    report = {
        **audit,
        "status": "complete_formal_validation_only_honghu_t14",
        "scientific_scope": "formal_validation_only; no test access or model selection",
        "dataset": "whu_hi_honghu",
        "protocol": f"p4_spatially_disjoint_split{args.split_index:02d}_10shot_patch15",
        "variant_id": args.variant,
        "branch_mask": config["model"]["visual_context_branch_mask"],
        "physical_group_count": 4 if args.variant in {"bg", "be"} else 0,
        "boundary_training_target": (
            config["optimization"]["image_edge_target"] if args.variant == "be" else None
        ),
        "training_samples": len(context["train_dataset"]),
        "validation_samples": len(context["val_dataset"]),
        "training_steps": int(config["optimization"]["steps"]),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "metrics": evaluation["metrics"],
        "boundary_interior_metrics": evaluation["boundary"],
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_count,
        "checkpoint": str(paths["checkpoint"].relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(paths["checkpoint"]),
        "prediction_artifact": str(paths["predictions"].relative_to(ROOT)),
        "prediction_artifact_sha256": sha256_file(paths["predictions"]),
        "elapsed_seconds": time.monotonic() - started,
    }
    paths["report"].write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"],
        "report": str(paths["report"].relative_to(ROOT)),
        "oa": report["metrics"]["overall_accuracy"],
        "macro_f1": report["metrics"]["macro_f1"],
    }, ensure_ascii=False))


def effective_config(
    base: dict[str, Any], variant: str, split_index: int, model_seed: int
) -> dict[str, Any]:
    config = deepcopy(base)
    config["project"]["seed"] = model_seed
    config["project"]["variant"] = variant
    config["dataset"]["split_index"] = split_index
    config["model"]["visual_context_branch_mask"] = list(
        SCALE_BRANCH_MASKS.get(variant, (True, True, True))
    )
    return config


def validate_config(config: dict[str, Any], variant: str) -> None:
    if variant not in HONGHU_T14_VARIANTS:
        raise ValueError("Unregistered HongHu T14 variant")
    if config["project"].get("scientific_scope") != "formal_validation_only":
        raise ValueError("HongHu T14 config must remain validation-only")
    dataset = config["dataset"]
    if dataset.get("patch_size") != 15 or dataset.get("shots_per_class") != 10:
        raise ValueError("HongHu T14 freezes patch15 and 10-shot")
    if int(dataset.get("split_index", 0)) not in range(1, 6):
        raise ValueError("HongHu T14 split must be 1..5")
    model = config["model"]
    for key in (
        "enable_semantic_fusion", "enable_semantic_boundary_router",
        "enable_class_evidence_fusion", "enable_agss",
    ):
        if model.get(key) is not False:
            raise ValueError(f"HongHu fine semantic/knowledge path must remain off: {key}")
    if int(model.get("physical_group_count", -1)) != 0:
        raise ValueError("Internal class-semantic group head must stay disabled")
    mask = model.get("visual_context_branch_mask")
    expected = list(SCALE_BRANCH_MASKS.get(variant, (True, True, True)))
    if mask != expected:
        raise ValueError("Variant branch mask differs from frozen registry")
    if int(config["knowledge"].get("physical_group_count", 0)) != 4:
        raise ValueError("HongHu family path is frozen to four reviewed groups")
    edge = config["optimization"]["image_edge_target"]
    if edge != {
        "method": "standardized_center_to_four_neighbor_mean_l2",
        "threshold_fit": "train_10shot_centers_only",
        "threshold_quantile": 0.5,
    }:
        raise ValueError("Image-edge target definition is not frozen")


def reconstruct_data(config: dict[str, Any]) -> dict[str, Any]:
    scene = load_honghu(ROOT / config["dataset"]["raw_root"])
    split_index = int(config["dataset"]["split_index"])
    split_dir = ROOT / config["dataset"]["split_root"] / f"split_{split_index:02d}"
    split = load_region_split(split_dir / "region_split.npz", scene.labels)
    selection = load_k_shot(
        split_dir / "train_10shot.npz", scene.labels, split.train_mask
    )
    standardizer = load_standardizer(split_dir / "train_only_standardizer.npz")
    val_coordinates = balanced_validation_coordinates(
        scene.labels,
        split.val_mask,
        per_class=int(config["dataset"]["validation_per_class"]),
        seed=int(config["dataset"]["validation_seed"]),
    )
    train_dataset = HyperspectralPatchDataset(
        scene.cube, scene.labels, selection.coordinates,
        patch_size=15, standardizer=standardizer,
    )
    val_dataset = HyperspectralPatchDataset(
        scene.cube, scene.labels, val_coordinates,
        patch_size=15, standardizer=standardizer,
    )
    boundary_mask = validation_boundary_mask(scene.labels, split.val_mask, val_coordinates)
    supervision_path = _project_file(Path(config["knowledge"]["supervision"]))
    supervision = json.loads(supervision_path.read_text(encoding="utf-8"))
    mapping = supervision.get("class_mapping", [])
    if len(mapping) != 22 or any(
        row.get("fine_label_physical_supervision") is not False for row in mapping
    ):
        raise ValueError("Only reviewed family mapping with fine supervision off is legal")
    class_group_ids = torch.tensor(
        [int(row["physical_evidence_group_id"]) for row in mapping], dtype=torch.long
    )
    if set(class_group_ids.tolist()) != {0, 1, 2, 3}:
        raise ValueError("Reviewed HongHu mapping must contain exactly four groups")
    return {
        "scene": scene, "split": split, "selection": selection,
        "standardizer": standardizer, "train_dataset": train_dataset,
        "val_dataset": val_dataset, "val_coordinates": val_coordinates,
        "boundary_mask": boundary_mask, "class_group_ids": class_group_ids,
        "supervision_sha256": sha256_file(supervision_path),
    }


def image_edge_targets(dataset: HyperspectralPatchDataset, config: dict[str, Any]) -> dict[str, Any]:
    scores = []
    for index in range(len(dataset)):
        patch, _, _ = dataset[index]
        center = patch.shape[-1] // 2
        spectrum = patch[:, center, center]
        neighbors = torch.stack((
            patch[:, center - 1, center], patch[:, center + 1, center],
            patch[:, center, center - 1], patch[:, center, center + 1],
        ))
        scores.append(float((neighbors - spectrum).square().mean(dim=1).sqrt().mean()))
    values = np.asarray(scores, dtype=np.float32)
    quantile = float(config["optimization"]["image_edge_target"]["threshold_quantile"])
    threshold = float(np.quantile(values, quantile))
    targets = np.ascontiguousarray(values >= threshold, dtype=np.bool_)
    if not targets.any() or targets.all():
        raise ValueError("Pre-registered image-edge target is degenerate")
    return {"scores": values, "targets": targets, "threshold": threshold}


def train(module, optimizer, context, gradient, config, variant, wavelengths, device):
    module.train(); losses = []
    dataset = context["train_dataset"]
    group_ids = context["class_group_ids"].to(device)
    for step in range(int(config["optimization"]["steps"])):
        generator = torch.Generator().manual_seed(int(config["project"]["seed"]) + step)
        indices = torch.randperm(len(dataset), generator=generator)[: int(config["dataset"]["batch_size"])]
        samples = [dataset[int(index)] for index in indices]
        patches = torch.stack([sample[0] for sample in samples]).to(device)
        targets = torch.stack([sample[1] for sample in samples]).to(device)
        optimizer.zero_grad(set_to_none=True)
        output = forward_variant(module, patches, variant, wavelengths)
        loss = F.cross_entropy(output["logits"], targets)
        if variant in {"bg", "be"}:
            loss = loss + float(config["optimization"]["physical_group_loss_weight"]) * F.cross_entropy(
                output["group_logits"], group_ids[targets]
            )
        if variant == "be":
            edge_targets = torch.from_numpy(gradient["targets"])[indices].to(device=device, dtype=torch.float32)
            loss = loss + float(config["optimization"]["image_edge_loss_weight"]) * F.binary_cross_entropy_with_logits(
                output["boundary_logits"], edge_targets
            )
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            module.parameters(), float(config["optimization"]["gradient_clip_norm"])
        )
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite HongHu T14 gradient")
        optimizer.step(); losses.append(float(loss.detach().cpu()))
    return losses


def forward_variant(module, patches, variant, wavelengths):
    base = module["base"]
    if variant in {"s1", "s3", "s5"}:
        visual = base.visual_branch(patches)
        return {"logits": visual.preliminary_logits, "scale_weights": None,
                "group_logits": None, "boundary_logits": None}
    base_output = base(
        patches, wavelength_mode="exact", wavelengths_nm=wavelengths,
        semantic_stage="full",
    )
    adapted = module["adapter"](
        base_output.visual.multi_scale_features,
        base_output.logits,
        base_output.spectral.features,
    )
    return {"logits": adapted.logits, "scale_weights": adapted.scale_weights,
            "group_logits": adapted.physical_group_logits,
            "boundary_logits": adapted.boundary_logits}


@torch.inference_mode()
def evaluate(module, context, config, variant, wavelengths, device):
    module.eval()
    loader = DataLoader(
        context["val_dataset"], batch_size=int(config["dataset"]["validation_batch_size"]),
        shuffle=False, num_workers=0, pin_memory=True,
    )
    predictions, targets_all, coordinates_all, scales = [], [], [], []
    for patches, targets, coordinates in loader:
        output = forward_variant(module, patches.to(device), variant, wavelengths)
        predictions.append(output["logits"].argmax(-1).cpu().numpy())
        targets_all.append(targets.numpy()); coordinates_all.append(coordinates.numpy())
        if output["scale_weights"] is not None:
            scales.append(output["scale_weights"].cpu().numpy())
    predictions = np.concatenate(predictions).astype(np.int64)
    targets = np.concatenate(targets_all).astype(np.int64)
    coordinates = np.concatenate(coordinates_all).astype(np.int64)
    if not np.array_equal(coordinates, context["val_coordinates"]):
        raise RuntimeError("Validation coordinate order changed")
    metrics = classification_report(predictions, targets, num_classes=22)
    boundary = boundary_classification_report(
        predictions, targets, context["boundary_mask"], num_classes=22
    )
    scale_weights = (
        np.concatenate(scales).astype(np.float32) if scales
        else np.empty((predictions.size, 0), dtype=np.float32)
    )
    return {"predictions": predictions, "targets": targets, "coordinates": coordinates,
            "scale_weights": scale_weights, "metrics": metrics.to_dict(),
            "boundary": boundary.to_dict()}


def output_paths(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Path]:
    root = ROOT / config["output"]["root"] / args.variant / "patch15" / f"split{args.split_index:02d}"
    defaults = {
        "report": root / f"seed{args.model_seed}.json",
        "checkpoint": root / f"seed{args.model_seed}.pt",
        "predictions": root / f"seed{args.model_seed}.npz",
    }
    for key, value in (("report", args.report), ("checkpoint", args.checkpoint),
                       ("predictions", args.prediction_artifact)):
        if value is not None:
            defaults[key] = _project_output(value)
    return defaults


def _project_file(path: Path) -> Path:
    resolved = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    resolved.relative_to(ROOT)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _project_output(path: Path) -> Path:
    resolved = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    resolved.relative_to(ROOT)
    return resolved


if __name__ == "__main__":
    main()
