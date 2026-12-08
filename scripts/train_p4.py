#!/usr/bin/env python3
"""Train No-Physical PhySem-Mamba with a spatially disjoint validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from physem.models import ParallelPhySemCenterMamba
from physem.datasets import (
    HyperspectralPatchDataset, load_honghu, load_k_shot, load_region_split,
    load_pavia_university, load_salinas, load_standardizer,
    ndarray_sha256,
    PCATransformedPatchDataset, fit_train_center_pca,
)
from physem.metrics import classification_report
from physem.utils.hashing import sha256_file, stable_hash
from physem.utils.reproducibility import seed_everything


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "physem_nonphysical"
DATASETS = ("pavia_university", "salinas", "honghu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Override the dataset configuration shipped with this release.",
    )
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True,
    )
    parser.add_argument("--split-index", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--shots-per-class", type=int, choices=(5, 10, 20, 50), default=10)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--validation-per-class", type=int, default=50)
    parser.add_argument("--validation-seed", type=int, default=48992)
    parser.add_argument("--patch-size", type=int, choices=(7, 9, 11, 13, 15), default=None)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.shots_per_class == 50 and args.dataset != "honghu":
        parser.error("50-shot is registered only for the HongHu P4 protocol")
    for name in ("report", "checkpoint", "model_config"):
        path = getattr(args, name)
        if path is not None and (path.is_absolute() or ".." in path.parts):
            raise ValueError(f"--{name} must stay inside the project")
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.patch_size is None:
        args.patch_size = 15 if args.dataset == "honghu" else 9

    config_path = (
        ROOT / args.model_config
        if args.model_config is not None
        else ROOT / f"configs/models/p4_{args.dataset}.yaml"
    )
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    smoke = config["smoke"]
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("No-Physical PhySem-Mamba training requires CUDA")
    seed_everything(args.model_seed, deterministic=True)
    if args.dataset == "salinas":
        scene = load_salinas(ROOT / "data/raw/salinas")
        split_root = "salinas"
    elif args.dataset == "honghu":
        scene = load_honghu(ROOT / "data/raw/whu_hi/WHU-Hi-HongHu")
        split_root = "honghu"
    else:
        scene = load_pavia_university(ROOT / "data/raw/pavia_university")
        split_root = "pavia_university"
    split_dir = (
        ROOT / "data/splits" / split_root / f"patch_{args.patch_size:02d}"
        / f"split_{args.split_index:02d}"
    )
    split = load_region_split(split_dir / "region_split.npz", scene.labels)
    standardizer_path = split_dir / "train_only_standardizer.npz"
    standardizer = load_standardizer(standardizer_path)
    selection_path = split_dir / f"train_{args.shots_per_class:02d}shot.npz"
    selection = load_k_shot(selection_path, scene.labels, split.train_mask)
    val_coordinates = _balanced_validation_coordinates(
        scene.labels, split.val_mask,
        per_class=args.validation_per_class, seed=args.validation_seed,
    )
    train_dataset = HyperspectralPatchDataset(
        scene.cube, scene.labels, selection.coordinates,
        patch_size=split.patch_size, standardizer=standardizer,
    )
    val_dataset = HyperspectralPatchDataset(
        scene.cube, scene.labels, val_coordinates,
        patch_size=split.patch_size, standardizer=standardizer,
    )
    pca = None
    if "pca_components" in config["hyperparameters"]:
        rows, columns = selection.coordinates.T
        standardized_centers = standardizer.transform(scene.cube[rows, columns, :])
        pca = fit_train_center_pca(
            standardized_centers, selection.coordinates,
            n_components=int(config["hyperparameters"]["pca_components"]),
        )
        train_dataset = PCATransformedPatchDataset(train_dataset, pca)
        val_dataset = PCATransformedPatchDataset(val_dataset, pca)
    batch_size = args.batch_size or int(smoke["batch_size"])
    generator = torch.Generator().manual_seed(args.model_seed)
    loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
        pin_memory=True, generator=generator,
    )
    model_input_bands = (
        int(pca.components.shape[0]) if pca is not None else scene.shape_hwb[-1]
    )
    model = _build_model(
        config, scene, split.patch_size, input_bands=model_input_bands,
    ).to(device)
    optimizer_class = torch.optim.Adam if smoke["optimizer"] == "adam" else torch.optim.AdamW
    optimizer = optimizer_class(
        model.parameters(), lr=float(smoke["learning_rate"]),
        weight_decay=float(smoke["weight_decay"]), foreach=False,
    )
    label_smoothing = float(config.get("hyperparameters", {}).get("label_smoothing", 0.0))
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    losses = []
    model.train()
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            patches, targets, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            patches, targets, _ = next(iterator)
        patches = patches.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        # Apply the augmentation settings in the selected configuration.
        patches = _candidate_augment(
            patches,
            hyperparameters=config.get("hyperparameters", {}),
        )
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(
            _logits(model(patches)), targets, label_smoothing=label_smoothing
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {MODEL_NAME} loss at step {step}")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient at step {step}")
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step % 100 == 0 or step == args.steps:
            print(json.dumps({"step": step, "loss": losses[-1]}), flush=True)
    training_seconds = perf_counter() - start
    metrics = _evaluate(model, val_dataset, scene.num_classes, device)

    checkpoint_path = ROOT / args.checkpoint
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(), "baseline": MODEL_NAME,
        "model_seed": args.model_seed, "split_sha256": split.split_sha256,
        "selection_sha256": selection.selection_sha256,
    }, checkpoint_path)
    effective = {
        "baseline": MODEL_NAME, "dataset": args.dataset,
        "split_index": args.split_index, "shots_per_class": args.shots_per_class,
        "model_seed": args.model_seed, "steps": args.steps,
        "batch_size": batch_size, "hyperparameters": config["hyperparameters"],
        "optimizer": {key: smoke[key] for key in ("optimizer", "learning_rate", "weight_decay")},
        "validation_per_class": args.validation_per_class,
        "validation_seed": args.validation_seed,
        "patch_size": args.patch_size,
        "spatial_scan_mode": "center",
    }
    report = {
        "status": "completed_validation_only_baseline", "scientific_result": False,
        "baseline": MODEL_NAME, "dataset": scene.name,
        "protocol": f"p4_spatially_disjoint_split{args.split_index:02d}_{args.shots_per_class:02d}shot_validation_only",
        "spatially_disjoint": True, "test_set_touched": False,
        "official_test_release_authorized": False,
        "test_coordinates_loaded_into_dataset": False,
        "split_index": args.split_index, "shots_per_class": args.shots_per_class,
        "patch_size": split.patch_size,
        "model_seed": args.model_seed, "training_steps": args.steps,
        "training_samples": len(train_dataset), "validation_samples": len(val_dataset),
        "validation_per_class": args.validation_per_class,
        "validation_seed": args.validation_seed,
        "validation_coordinates_sha256": ndarray_sha256(val_coordinates),
        "split_sha256": split.split_sha256,
        "selection_sha256": selection.selection_sha256,
        "selection_file_sha256": sha256_file(selection_path),
        "standardizer_file_sha256": sha256_file(standardizer_path),
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256_file(config_path),
        "effective_config_sha256": stable_hash(effective),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "spatial_scan_mode": "center",
        "initial_loss": losses[0], "final_loss": losses[-1],
        "label_smoothing": label_smoothing,
        "metrics": metrics.to_dict(), "training_seconds": training_seconds,
        "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }
    if pca is not None:
        report["train_center_pca"] = pca.to_dict()
    target = ROOT / args.report
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"macro_f1": metrics.macro_f1, "overall_accuracy": metrics.overall_accuracy}))


def _build_model(
    config,
    scene,
    patch_size,
    *,
    input_bands=None,
):
    hp = config["hyperparameters"]
    common = {
        "input_bands": int(scene.shape_hwb[-1] if input_bands is None else input_bands),
        "num_classes": scene.num_classes,
    }
    return _NonPhysicalPhySemClassifier(ParallelPhySemCenterMamba(
        in_bands=common["input_bands"], patch_size=patch_size,
        d_model=int(hp["d_model"]), text_dim=int(hp["text_dim"]),
        num_classes=common["num_classes"], max_bands=int(hp["max_bands"]),
        scale_kernels=tuple(int(value) for value in hp["scale_kernels"]),
        visual_backbone=str(hp.get("visual_backbone", "paper_centermamba")),
        visual_scan_backend=str(hp["visual_scan_backend"]),
        spectral_scan_backend=str(hp["spectral_scan_backend"]),
        visual_scan_layers=int(hp["visual_scan_layers"]),
        spectral_scan_layers=int(hp["spectral_scan_layers"]),
        psb_hidden_dim=int(hp["psb_hidden_dim"]), pair_mode="predicted_top2",
        preliminary_residual=True, enable_agss=False,
        enable_semantic_fusion=False, enable_semantic_boundary_router=False,
        enable_class_evidence_fusion=False, physical_group_count=0,
        dropout=float(hp["dropout"]), mamba_d_state=int(hp["mamba_d_state"]),
        mamba_d_conv=int(hp["mamba_d_conv"]), mamba_expand=int(hp["mamba_expand"]),
        paper_spectral_group_width=int(hp["paper_spectral_group_width"]),
        paper_fusion_reduction=int(hp["paper_fusion_reduction"]),
        paper_spatial_scan_mode=str(
            hp.get("paper_spatial_scan_mode", "center")
        ),
        robust_embed_dim=int(hp.get("robust_embed_dim", 128)),
        robust_depth=int(hp.get("robust_depth", 6)),
        robust_heads=int(hp.get("robust_heads", 8)),
        robust_kernel_size=int(hp.get("robust_kernel_size", 3)),
        robust_keep_ratio=float(hp.get("robust_keep_ratio", 0.4)),
        robust_group_num=int(hp.get("robust_group_num", 4)),
    ))


class _NonPhysicalPhySemClassifier(nn.Module):
    """PhySem architecture with every physical/semantic input disabled."""

    def __init__(self, model: ParallelPhySemCenterMamba) -> None:
        super().__init__()
        self.model = model

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.model(patches, wavelength_mode="index_only").logits


@torch.inference_mode()
def _evaluate(model, dataset, num_classes, device):
    model.eval(); predictions = []; targets = []
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    for patches, batch_targets, _ in loader:
        logits = _logits(model(patches.to(device, non_blocking=True)))
        predictions.append(logits.argmax(dim=-1).cpu().numpy())
        targets.append(batch_targets.numpy())
    return classification_report(
        np.concatenate(predictions).astype(np.int64),
        np.concatenate(targets).astype(np.int64), num_classes=num_classes,
    )


def _logits(output):
    """Normalize tensor and auditable structured classifier outputs."""
    logits = output.logits if hasattr(output, "logits") else output
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise TypeError("Classifier output must provide rank-2 logits")
    return logits


def _candidate_augment(patches: torch.Tensor, *, hyperparameters: dict) -> torch.Tensor:
    """Apply label-preserving patch augmentation for explicit candidates only.

    Spatial flips/quarter-turns preserve the centre-pixel label and reduce the
    tendency to memorize the fixed orientation of the few-shot training tiles.
    Optional spectral jitter is deliberately small and acts in standardized
    space.  The operation is disabled unless a candidate config opts in.
    """
    if not bool(hyperparameters.get("spatial_augmentation", False)):
        return patches
    out = patches
    batch = out.shape[0]
    # Per-sample transforms avoid making a whole mini-batch share one view.
    for index in range(batch):
        k = int(torch.randint(0, 4, (), device=out.device).item())
        sample = out[index]
        if k:
            sample = torch.rot90(sample, k=k, dims=(-2, -1))
        if bool(torch.randint(0, 2, (), device=out.device).item()):
            sample = torch.flip(sample, dims=(-1,))
        if bool(torch.randint(0, 2, (), device=out.device).item()):
            sample = torch.flip(sample, dims=(-2,))
        out[index] = sample
    noise_std = float(hyperparameters.get("spectral_noise_std", 0.0))
    if noise_std > 0:
        out = out + noise_std * torch.randn_like(out)
    return out


def _balanced_validation_coordinates(labels, mask, *, per_class, seed):
    rng = np.random.default_rng(seed); parts = []
    for class_id in range(1, int(labels.max()) + 1):
        candidates = np.argwhere(mask & (labels == class_id)).astype(np.int64)
        count = min(per_class, candidates.shape[0])
        parts.append(candidates[rng.choice(candidates.shape[0], count, replace=False)])
    return np.concatenate(parts)


if __name__ == "__main__":
    main()
