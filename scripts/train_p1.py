#!/usr/bin/env python3
"""Train No-Physical PhySem-Mamba with the published random-pixel split."""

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

from physem.datasets import (
    PCATransformedPatchDataset, ZeroPaddedNormalizedPatchDataset,
    fit_train_center_pca, load_honghu, load_indian_pines,
    load_paper_random_pixel_split, load_pavia_university, load_salinas,
    load_standardizer, ndarray_sha256,
)
from physem.metrics import classification_report
from physem.utils.hashing import sha256_file, stable_hash
from physem.utils.reproducibility import seed_everything
from scripts.train_p4 import (
    MODEL_NAME,
    _build_model,
    _candidate_augment,
    _logits,
)


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "indian_pines": ROOT / "configs/experiments/centermamba_paper_indian_pines.yaml",
    "pavia_university": ROOT / "configs/experiments/centermamba_paper_pavia_university.yaml",
    "salinas": ROOT / "configs/experiments/centermamba_paper_salinas.yaml",
    "honghu": ROOT / "configs/experiments/centermamba_paper_honghu.yaml",
}


def _inverse_frequency_class_weights(
    targets: np.ndarray, *, num_classes: int, device: torch.device,
    power: float = 1.0,
) -> torch.Tensor:
    """Return powered inverse-frequency weights for a disclosed split.

    ``power=1`` exactly preserves the historical inverse-frequency behavior;
    ``power=0`` is uniform weighting.  Candidate configs may use an
    intermediate, explicitly recorded value to avoid over-correcting rare
    classes.  The helper rejects extrapolating powers so a typo cannot silently
    create extreme loss weights.
    """
    if not 0.0 <= float(power) <= 1.0:
        raise ValueError("class_balance_power must be in [0, 1]")
    counts = np.bincount(
        np.asarray(targets, dtype=np.int64), minlength=num_classes
    )
    if counts.shape[0] != num_classes or np.any(counts <= 0):
        raise ValueError("class-balanced P1 loss requires every class in training")
    inverse = counts.sum() / (num_classes * counts.astype(np.float64))
    # Do not renormalize: power=1 must remain bit-for-bit compatible with the
    # already reported P1 candidates, while power=0 intentionally gives ones.
    weights = np.power(inverse, float(power))
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def _configured_pca_components(model_config: dict) -> int:
    """Resolve the frozen PCA rank without silently collapsing candidates."""
    value = model_config.get("hyperparameters", {}).get("pca_components", 30)
    if isinstance(value, bool):
        raise ValueError("pca_components must be a positive integer")
    try:
        components = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("pca_components must be a positive integer") from error
    if components < 1 or components != value:
        raise ValueError("pca_components must be a positive integer")
    return components


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Override the dataset configuration shipped with this release.",
    )
    parser.add_argument("--dataset", choices=tuple(EXPERIMENTS), required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patch-size", type=int, choices=(7, 9, 11, 13, 15), default=None)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    for name in ("report", "checkpoint", "model_config"):
        path = getattr(args, name)
        if path is not None and (path.is_absolute() or ".." in path.parts):
            raise ValueError(f"--{name} must stay inside the project")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    experiment_path = EXPERIMENTS[args.dataset]
    experiment = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
    dataset_config = experiment["dataset"]
    scene = _load_scene(args.dataset, ROOT / dataset_config["root"])
    split_path = ROOT / dataset_config["split"]
    standardizer_path = ROOT / dataset_config["standardizer"]
    split = load_paper_random_pixel_split(split_path)
    standardizer = load_standardizer(standardizer_path)
    if standardizer.sample_count != scene.cube.shape[0] * scene.cube.shape[1]:
        raise ValueError("P1 requires the disclosed full-scene standardizer")
    patch_size = (
        int(args.patch_size)
        if args.patch_size is not None
        else int(dataset_config["patch_size"])
    )
    seed_everything(args.model_seed, deterministic=True)

    effective_train_coordinates = np.ascontiguousarray(split.train_coordinates)
    effective_train_targets = np.ascontiguousarray(split.train_targets)

    train = ZeroPaddedNormalizedPatchDataset(
        scene.cube, effective_train_coordinates, effective_train_targets,
        patch_size=patch_size, standardizer=standardizer,
    )
    test = ZeroPaddedNormalizedPatchDataset(
        scene.cube, split.test_coordinates, split.test_targets,
        patch_size=patch_size, standardizer=standardizer,
    )
    pca = None
    config_path = ROOT / (
        args.model_config or f"configs/models/p1_{args.dataset}.yaml"
    )
    model_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if "pca_components" in model_config["hyperparameters"]:
        rows, columns = effective_train_coordinates.T
        centers = standardizer.transform(scene.cube[rows, columns, :])
        pca_components = _configured_pca_components(model_config)
        pca = fit_train_center_pca(
            centers,
            effective_train_coordinates,
            n_components=pca_components,
        )
        # P1 evaluation can contain hundreds of thousands of heavily
        # overlapping patches.  Project the normalized padded cube exactly
        # once and share it between train/test coordinate views; this preserves
        # the frozen PCA mathematics while avoiding repeated per-patch GEMMs.
        train = PCATransformedPatchDataset(
            train, pca, preproject_padded_cube=True
        )
        test = PCATransformedPatchDataset(
            test, pca, projected_padded_cube=train.projected_padded_cube
        )

    start = perf_counter()
    smoke = model_config["smoke"]
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("Neural P1 training requires CUDA")
    model_input_bands = (
        int(pca.components.shape[0]) if pca is not None else scene.shape_hwb[-1]
    )
    model = _build_model(
        model_config, scene, patch_size,
        input_bands=model_input_bands,
    ).to(device)
    hyperparameters = model_config.get("hyperparameters", {})
    class_loss_weights = None
    class_balance_power = float(hyperparameters.get("class_balance_power", 1.0))
    if bool(hyperparameters.get("class_balanced_loss", False)):
        class_loss_weights = _inverse_frequency_class_weights(
            effective_train_targets,
            num_classes=scene.num_classes,
            device=device,
            power=class_balance_power,
        )
    elif "class_balance_power" in hyperparameters:
        raise ValueError(
            "class_balance_power requires class_balanced_loss=true"
        )
    label_smoothing = float(hyperparameters.get("label_smoothing", 0.0))
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    optimizer_type = torch.optim.Adam if smoke["optimizer"] == "adam" else torch.optim.AdamW
    optimizer = optimizer_type(
        model.parameters(), lr=float(smoke["learning_rate"]),
        weight_decay=float(smoke["weight_decay"]), foreach=False,
    )
    generator = torch.Generator().manual_seed(args.model_seed)
    loader = DataLoader(train, batch_size=32, shuffle=True, generator=generator,
                        num_workers=0, pin_memory=True)
    torch.cuda.reset_peak_memory_stats(device)
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0; count = 0
        for patches, targets, _ in loader:
            patches, targets = patches.to(device), targets.to(device)
            patches = _candidate_augment(
                patches, hyperparameters=hyperparameters
            )
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                _logits(model(patches)), targets, weight=class_loss_weights,
                label_smoothing=label_smoothing,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite P1 loss at epoch {epoch}")
            loss.backward()
            gradient = nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if not torch.isfinite(gradient):
                raise FloatingPointError("Non-finite P1 gradient")
            optimizer.step(); total += float(loss.detach()) * targets.numel(); count += targets.numel()
        losses.append(total / count)
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            print(json.dumps({"epoch": epoch, "loss": losses[-1]}), flush=True)
    predictions = _predict(model, test, device)
    checkpoint = ROOT / args.checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "baseline": MODEL_NAME,
                "model_seed": args.model_seed, "split_sha256": split.split_sha256,
                "effective_train_coordinates_sha256": ndarray_sha256(
                    effective_train_coordinates
                )}, checkpoint)
    resource = {
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(device) / 1048576,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "initial_loss": losses[0], "final_loss": losses[-1],
        "prediction_sha256": ndarray_sha256(predictions),
    }
    if class_loss_weights is not None:
        resource["class_loss_weights"] = [
            float(value) for value in class_loss_weights.detach().cpu().tolist()
        ]
        resource["class_balance_power"] = class_balance_power
    resource["label_smoothing"] = label_smoothing
    resource["candidate_augmentation"] = {
        "spatial": bool(hyperparameters.get("spatial_augmentation", False)),
        "spectral_noise_std": float(
            hyperparameters.get("spectral_noise_std", 0.0)
        ),
    }


    metrics = classification_report(predictions, split.test_targets, num_classes=scene.num_classes)
    effective = {
        "baseline": MODEL_NAME, "dataset": args.dataset,
        "model_seed": args.model_seed,
        "epochs": args.epochs,
        "patch_size": patch_size, "split_sha256": split.split_sha256,
        "model_config": model_config,
        "effective_train_coordinates_sha256": ndarray_sha256(
            effective_train_coordinates
        ),
        "effective_train_targets_sha256": ndarray_sha256(effective_train_targets),
    }
    report = {
        "status": "completed_p1_physem_nonphysical",
        "scientific_result": False,
        "protocol": "p1_centermamba_paper_random_pixel",
        "spatially_disjoint": False, "test_set_touched": True,
        "test_usage": "single evaluation after fixed training budget; P1 only",
        "dataset": scene.name, "baseline": MODEL_NAME,
        "split_seed": split.seed,
        "model_seed": args.model_seed,
        "split_sha256": split.split_sha256, "patch_size": patch_size,
        "epochs": args.epochs,
        "train_samples": len(train), "test_samples": len(test),
        "normalization_scope": "full_scene_paper_compatible",
        "metrics": metrics.to_dict(), "elapsed_seconds": perf_counter() - start,
        "split_file_sha256": sha256_file(split_path),
        "standardizer_file_sha256": sha256_file(standardizer_path),
        "config": str(config_path.relative_to(ROOT)), "config_sha256": sha256_file(config_path),
        "effective_config_sha256": stable_hash(effective), **resource,
    }
    if pca is not None:
        report["train_center_pca"] = pca.to_dict()
    target = ROOT / args.report
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"oa": metrics.overall_accuracy, "f1": metrics.macro_f1}))


@torch.inference_mode()
def _predict(model, dataset, device) -> np.ndarray:
    model.eval(); output = []
    for patches, _, _ in DataLoader(dataset, batch_size=128, shuffle=False,
                                     num_workers=0, pin_memory=True):
        logits = _logits(model(patches.to(device)))
        output.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(output).astype(np.int64)


def _load_scene(name: str, root: Path):
    return {
        "indian_pines": load_indian_pines,
        "pavia_university": load_pavia_university,
        "salinas": load_salinas,
        "honghu": load_honghu,
    }[name](root)


if __name__ == "__main__":
    main()
