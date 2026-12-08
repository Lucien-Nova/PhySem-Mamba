#!/usr/bin/env python3
"""Run resumable three-phase Toulouse training with explicit checkpoint policy."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

from physem.datasets import (
    ToulousePatchDataset,
    ToulouseTrainingCandidates,
    build_toulouse_t1_train_candidates,
    load_labeled_center_boundary_flags,
    load_standardizer,
    load_toulouse,
    load_toulouse_group_splits,
    load_toulouse_labeled_index,
    load_toulouse_nested_k_shot,
    load_toulouse_nested_spatial_holdout,
    load_toulouse_official_split,
    load_toulouse_sparse_chunk_cache,
    load_toulouse_t1_k_shot,
    ndarray_sha256,
)
from physem.losses import PhySemLossWeights, parallel_physem_loss
from physem.metrics import boundary_classification_report, classification_report
from physem.utils.checkpoint import load_checkpoint, save_checkpoint
from physem.utils.hashing import sha256_file, stable_hash
from physem.utils.reproducibility import seed_everything
from physem.utils.run_logging import JsonlLogger
from scripts.toulouse_model import _build_model, _load_semantic_inputs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABLATION_VARIANTS = tuple(f"a{index}" for index in range(8))
COMPONENT_VARIANTS = (
    "full",
    "no_wat",
    "no_agss",
    "no_semantic_fusion",
    "no_psb_msba",
)
PHYSICAL_CONTROLS = (
    "exact",
    "index_only",
    "shuffled",
    "constant",
    "shuffled_knowledge",
    "dummy_knowledge",
    "attribute_swapped",
    "attribute_dissimilar",
    "wrong_interval",
)
COUNTERFACTUAL_CONTROLS = (
    "index_only",
    "shuffled",
    "attribute_swapped",
    "wrong_interval",
)
SHUFFLED_WAVELENGTH_SEED = 83001
DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "experiments"
    / "toulouse_full.yaml"
)


class _BoundaryDataset(Dataset):
    def __init__(self, base: ToulousePatchDataset, flags: torch.Tensor) -> None:
        if flags.dtype != torch.bool or flags.shape != (len(base),):
            raise ValueError("Boundary flags must align with the patch dataset")
        self.base = base
        self.flags = flags

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, item: int):
        patch, target, coordinate = self.base[item]
        return patch, target, coordinate, self.flags[item]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument("--split-index", type=int, default=None)
    parser.add_argument("--shots-per-class", type=int, choices=(5, 10, 20), default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--split-artifact-root", type=Path, default=None)
    parser.add_argument(
        "--candidate-protocol",
        choices=("official_train_plus_buffered_pool", "custom_nested_spatial_block_train_pool_v1"),
        default=None,
        help="Explicitly select the audited Toulouse training protocol.",
    )
    parser.add_argument(
        "--visual-pca-artifact",
        type=Path,
        default=None,
        help="Leakage-safe train-center PCA artifact for this official split.",
    )
    parser.add_argument(
        "--empirical-anchor-artifact",
        type=Path,
        default=None,
        help="Leakage-safe train-center empirical class-anchor artifact.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--nested-holdout",
        type=Path,
        default=None,
        help="Custom nested holdout NPZ relative to the project root.",
    )
    parser.add_argument(
        "--fixed-endpoint",
        action="store_true",
        help="Disable all validation reads and save phase-end last checkpoints only.",
    )
    parser.add_argument(
        "--ablation-variant",
        choices=ABLATION_VARIANTS,
        default=None,
        help="Frozen CenterMamba-to-PhySem ladder variant A0--A7.",
    )
    parser.add_argument(
        "--component-variant",
        choices=COMPONENT_VARIANTS,
        default=None,
        help=(
            "Strict single-factor component identity. This starts from the "
            "full A7 path and disables exactly one registered component."
        ),
    )
    parser.add_argument(
        "--physical-control",
        choices=PHYSICAL_CONTROLS,
        default=None,
        help="Frozen E3 training-level physical control.",
    )
    position_group = parser.add_mutually_exclusive_group()
    position_group.add_argument(
        "--disable-band-position",
        action="store_true",
        help="Disable the learned band-position embedding for strict wavelength controls.",
    )
    position_group.add_argument(
        "--enable-band-position",
        action="store_true",
        help="Enable the learned band-position embedding for an explicit shortcut control.",
    )
    parser.add_argument(
        "--counterfactual-weight",
        type=float,
        default=None,
        help="Override the counterfactual weight in non-warmup phases.",
    )
    parser.add_argument(
        "--counterfactual-margin",
        type=float,
        default=None,
        help="Override the paired physical-control margin in [0,1].",
    )
    parser.add_argument(
        "--matched-ablation-losses",
        action="store_true",
        help="Use the A7 auxiliary-loss schedule for A0/A7 causal matching.",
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
        help="Override the semantic-logit fusion mode for a registered diagnostic.",
    )
    parser.add_argument(
        "--fusion-alpha",
        type=float,
        default=None,
        help="Override visual weight when semantic-fusion-mode=fixed.",
    )
    parser.add_argument(
        "--semantic-temperature",
        type=float,
        default=None,
        help="Override the prototype-logit temperature for a registered diagnostic.",
    )
    parser.add_argument(
        "--agss-eta",
        type=float,
        default=None,
        help="Override AGSS Delta modulation strength for a registered diagnostic.",
    )
    parser.add_argument(
        "--agss-gamma",
        type=float,
        default=None,
        help="Override AGSS support-logit strength for a registered diagnostic.",
    )
    parser.add_argument(
        "--agss-gate-mode",
        choices=("simplex", "mean_one"),
        default=None,
        help="Override AGSS gate normalization for a registered diagnostic.",
    )
    parser.add_argument(
        "--agss-feature-scale",
        type=float,
        default=None,
        help=(
            "Override bounded AGSS token-contrast modulation strength "
            "in [0,1]."
        ),
    )
    parser.add_argument(
        "--index-support-mode",
        choices=("exact", "uniform_proxy"),
        default=None,
        help=(
            "Choose the knowledge-support grid for exact or index-only "
            "token coordinates. uniform_proxy uses the same endpoint range "
            "with uniform spacing; it changes knowledge support, not just AGSS."
        ),
    )
    parser.add_argument(
        "--disable-agss",
        action="store_true",
        help="Disable AGSS while retaining the remaining configured model path.",
    )
    parser.add_argument(
        "--enable-class-evidence-fusion",
        action="store_true",
        help="Mechanism-diagnostic candidate; not part of frozen A7.",
    )
    parser.add_argument(
        "--distinct-evidence-negatives",
        action="store_true",
        help="Mechanism candidate excluding near-identical physical margin negatives.",
    )
    parser.add_argument(
        "--visual-context-branch",
        type=int,
        choices=(1, 3, 5),
        default=None,
        help="Parameter-matched MSCM control: keep only the selected 1/3/5 branch contribution.",
    )
    parser.add_argument(
        "--stop-after-phase",
        choices=("visual_warmup", "wavelength_semantic_alignment", "evidence_boundary_calibration"),
        default=None,
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    _apply_cli_overrides(config, args)
    if args.nested_holdout is not None:
        config["dataset"]["candidate_protocol"] = (
            "custom_nested_spatial_block_train_pool_v1"
        )
        config["project"]["fixed_endpoint"] = bool(args.fixed_endpoint)
    _validate_config(config)
    if args.nested_holdout is not None and not args.fixed_endpoint:
        raise ValueError("Custom nested training requires --fixed-endpoint")
    seed = int(config["project"]["seed"])
    seed_everything(seed, deterministic=True)
    device = torch.device(config["optimization"]["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage 9 Toulouse training requires CUDA")

    scene = load_toulouse(
        PROJECT_ROOT / "data" / "raw" / "toulouse" / "TlseHypDataSet"
    )
    semantic = _load_semantic_inputs(config, scene, device)
    if semantic is None:
        raise ValueError("Stage 9 requires reviewed semantic inputs")
    confidence_mode = str(
        config.get("knowledge", {}).get("confidence_mode", "curated")
    )
    if confidence_mode == "uniform":
        knowledge = semantic["knowledge"]
        semantic = {
            **semantic,
            "knowledge": replace(
                knowledge,
                attribute_confidence=torch.ones_like(
                    knowledge.attribute_confidence
                ),
            ),
            "metadata": {
                **semantic["metadata"],
                "knowledge_confidence_mode": "uniform",
                "knowledge_confidence_value": 1.0,
            },
        }
    index = load_toulouse_labeled_index(
        PROJECT_ROOT / "data" / "processed" / "toulouse" / "labeled_index.npz"
    )
    dataset_config = config["dataset"]
    shots = int(dataset_config["shots_per_class"])
    if args.nested_holdout is None:
        split_root = (
            PROJECT_ROOT
            / dataset_config.get("split_artifact_root", "data/splits/toulouse")
        ).resolve()
        try:
            split_root.relative_to(PROJECT_ROOT)
        except ValueError as error:
            raise ValueError(
                "dataset.split_artifact_root must stay inside the project"
            ) from error
        split_dir = split_root / f"split_{int(dataset_config['split_index']):02d}"
        split = load_toulouse_official_split(
            split_dir / "official_split.npz", scene, index
        )
        if int(dataset_config["patch_size"]) != split.patch_size:
            raise ValueError(
                "Configured patch_size differs from the audited split artifact"
            )
        candidates = build_toulouse_t1_train_candidates(scene, index, split)
        selection = load_toulouse_t1_k_shot(
            split_dir / f"train_{shots:02d}shot_t1.npz", index, candidates
        )
        standardizer = load_standardizer(
            split_dir / f"train_{shots:02d}shot_t1_standardizer.npz"
        )
        validation_indices: np.ndarray | None = split.val_indices
    else:
        nested_path = (PROJECT_ROOT / args.nested_holdout).resolve()
        try:
            nested_path.relative_to(PROJECT_ROOT)
        except ValueError as error:
            raise ValueError("--nested-holdout must stay inside the project") from error
        group_splits = load_toulouse_group_splits(
            PROJECT_ROOT / "data/processed/toulouse/official_group_splits.npz"
        )
        split = load_toulouse_nested_spatial_holdout(
            nested_path, scene, index, group_splits
        )
        if int(dataset_config["patch_size"]) != split.patch_size:
            raise ValueError("Configured patch_size differs from nested holdout")
        split_dir = nested_path.parent
        candidate_hash = stable_hash(
            {
                "protocol": split.protocol,
                "holdout_sha256": split.holdout_sha256,
                "training_indices_sha256": ndarray_sha256(split.train_indices),
            }
        )
        candidates = ToulouseTrainingCandidates(
            protocol=split.protocol,
            sample_indices=split.train_indices,
            class_counts=split.class_counts["train"],
            minimum_candidate_to_eval_chebyshev_m={
                "candidate_development": (
                    split.minimum_cross_role_chebyshev_m["train_development"]
                ),
                "candidate_confirmation": (
                    split.minimum_cross_role_chebyshev_m["train_confirmation"]
                ),
            },
            candidate_sha256=candidate_hash,
        )
        selection = load_toulouse_nested_k_shot(
            split_dir / f"train_{shots:02d}shot.npz", index, split
        )
        standardizer = load_standardizer(
            split_dir / f"train_{shots:02d}shot_standardizer.npz"
        )
        validation_indices = None
    boundary = load_labeled_center_boundary_flags(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "toulouse"
        / "labeled_boundary_flags.npz",
        expected_labeled_index_sha256=index.index_sha256,
    )
    width = int(dataset_config["boundary_width"])
    train_flags = torch.from_numpy(
        boundary.for_width(width)[selection.sample_indices].copy()
    )
    validation_flags = (
        None
        if validation_indices is None
        else boundary.for_width(width)[validation_indices].copy()
    )
    cache = load_toulouse_sparse_chunk_cache(
        scene,
        index,
        PROJECT_ROOT / "data" / "processed" / "toulouse" / "spatial_chunks_64",
    )
    train_base = ToulousePatchDataset(
        scene,
        index,
        selection.sample_indices,
        patch_size=split.patch_size,
        standardizer=standardizer,
        spatial_cache=cache,
    )
    validation_dataset = (
        None
        if validation_indices is None
        else ToulousePatchDataset(
            scene,
            index,
            validation_indices,
            patch_size=split.patch_size,
            standardizer=standardizer,
            spatial_cache=cache,
        )
    )
    train_dataset = _BoundaryDataset(train_base, train_flags)
    try:
        _run_training(
            config,
            config_path,
            scene,
            split,
            candidates,
            selection,
            boundary,
            train_dataset,
            validation_dataset,
            validation_flags,
            semantic,
            device,
            args.resume.resolve() if args.resume is not None else None,
            fixed_endpoint=bool(args.fixed_endpoint),
            matched_ablation_losses=bool(
                config["project"].get("matched_ablation_losses", False)
            ),
        )
    finally:
        train_base.close()
        if validation_dataset is not None:
            validation_dataset.close()
        cache.close()


def _run_training(
    config: dict[str, Any],
    config_path: Path,
    scene: Any,
    split: Any,
    candidates: Any,
    selection: Any,
    boundary: Any,
    train_dataset: Dataset,
    validation_dataset: Dataset | None,
    validation_flags: np.ndarray | None,
    semantic: dict[str, Any],
    device: torch.device,
    resume_path: Path | None,
    *,
    fixed_endpoint: bool = False,
    matched_ablation_losses: bool = False,
) -> None:
    model = _build_model(config, scene.band_count, scene.num_classes).to(device)
    optimization = config["optimization"]
    phases = optimization["phases"]
    output_dir = PROJECT_ROOT / config["output"]["directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = PROJECT_ROOT / config["output"]["log"]
    if resume_path is None and log_path.exists():
        log_path.unlink()
    logger = JsonlLogger(log_path)
    split_hash = getattr(split, "holdout_sha256", None)
    if split_hash is None:
        split_hash = split.split_sha256
    metadata_base = {
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256_file(config_path),
        "config_content_sha256": stable_hash(config),
        "split_sha256": split_hash,
        "candidate_sha256": candidates.candidate_sha256,
        "selection_sha256": selection.selection_sha256,
        "boundary_sha256": boundary.boundary_sha256,
        "scientific_result": False,
        "test_set_touched": False,
        "model_seed": int(config["project"]["seed"]),
        "ablation_variant": config["model"].get("ablation_variant", "a7"),
        "component_variant": config["model"].get(
            "component_variant", "legacy_ladder"
        ),
        "matched_ablation_losses": bool(matched_ablation_losses),
        "loss_profile": config["project"].get("loss_profile", "unspecified"),
        "physical_control": config["model"].get("physical_control", "exact"),
        "use_band_position": bool(
            config["model"].get("use_band_position", True)
        ),
        "index_support_mode": str(
            config["model"].get("index_support_mode", "exact")
        ),
        "enable_agss": bool(config["model"].get("enable_agss", True)),
        "enable_semantic_fusion": bool(
            config["model"].get("enable_semantic_fusion", True)
        ),
        "enable_semantic_boundary_router": bool(
            config["model"].get("enable_semantic_boundary_router", True)
        ),
        "agss_feature_scale": float(
            config["model"].get("agss_feature_scale", 0.0)
        ),
        "semantic_fusion_mode": str(
            config["model"].get("semantic_fusion_mode", "fixed")
        ),
        "semantic_temperature": float(
            config["model"].get("semantic_temperature", 0.07)
        ),
        "fusion_alpha": float(config["model"].get("fusion_alpha", 0.5)),
        "boundary_router_fusion_mode": str(
            config["model"].get("boundary_router_fusion_mode", "replace")
        ),
        "agss_gate_mode": str(config["model"].get("agss_gate_mode", "bounded")),
        "agss_gamma": float(config["model"].get("agss_gamma", 1.0)),
        "agss_eta": float(config["model"].get("agss_eta", 1.0)),
        "checkpoint_selection": (
            "fixed_phase_endpoint" if fixed_endpoint else "validation_macro_f1"
        ),
        "validation_during_training": not fixed_endpoint,
        **semantic["metadata"],
    }
    if config["model"].get("physical_control", "exact") == "shuffled":
        generator = torch.Generator(device="cpu").manual_seed(
            SHUFFLED_WAVELENGTH_SEED
        )
        permutation = torch.randperm(scene.wavelength_nm.size, generator=generator)
        metadata_base["wavelength_permutation"] = {
            "rng": "torch.Generator(device=cpu)",
            "seed": SHUFFLED_WAVELENGTH_SEED,
            "band_count": int(scene.wavelength_nm.size),
            "indices": permutation.tolist(),
            "sha256": stable_hash(permutation.tolist()),
        }
    if hasattr(split, "holdout_sha256"):
        metadata_base.update(
            {
                "nested_holdout_sha256": split.holdout_sha256,
                "source_official_split_index": split.source_split_index,
                "not_an_official_split": True,
            }
        )
    else:
        metadata_base["official_split_sha256"] = split.split_sha256
    projection_metadata = getattr(model, "visual_projection_metadata", None)
    if projection_metadata is not None:
        metadata_base["visual_projection"] = projection_metadata
    anchor_metadata = getattr(model, "empirical_anchor_metadata", None)
    if anchor_metadata is not None:
        metadata_base["empirical_anchor"] = anchor_metadata
    wavelengths = torch.tensor(
        scene.wavelength_nm, dtype=torch.float32, device=device
    )
    if fixed_endpoint and validation_dataset is not None:
        raise ValueError("Fixed-endpoint training must not receive validation data")
    if (validation_dataset is None) != (validation_flags is None):
        raise ValueError("Validation dataset and boundary flags must both be present or absent")
    validation_loader = (
        None
        if validation_dataset is None
        else DataLoader(
            validation_dataset,
            batch_size=int(config["dataset"]["validation_batch_size"]),
            shuffle=False,
            num_workers=int(config["dataset"]["num_workers"]),
            pin_memory=True,
        )
    )

    start_phase = 0
    start_phase_step = 0
    global_step = 0
    resume_payload: dict[str, Any] | None = None
    if resume_path is not None:
        resume_payload = torch.load(
            resume_path, map_location=device, weights_only=False
        )
        resume_metadata = resume_payload.get("metadata", {})
        if resume_metadata.get("config_sha256") != metadata_base["config_sha256"]:
            raise ValueError("Resume checkpoint config hash differs")
        if (
            resume_metadata.get("config_content_sha256")
            != metadata_base["config_content_sha256"]
        ):
            raise ValueError("Resume checkpoint effective config differs")
        if resume_metadata.get("selection_sha256") != selection.selection_sha256:
            raise ValueError("Resume checkpoint training selection differs")
        model.load_state_dict(resume_payload["model"])
        start_phase = int(resume_metadata["phase_index"])
        start_phase_step = int(resume_metadata["phase_step"])
        global_step = int(resume_payload["global_step"])
        if start_phase_step >= int(phases[start_phase]["steps"]):
            start_phase += 1
            start_phase_step = 0
        logger.log(
            "run_resumed",
            checkpoint=str(resume_path.relative_to(PROJECT_ROOT)),
            phase_index=start_phase,
            phase_step=start_phase_step,
            global_step=global_step,
        )
    else:
        logger.log("run_started", metadata=metadata_base, device=str(device))

    phase_reports: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)
    for phase_index in range(start_phase, len(phases)):
        phase = phases[phase_index]
        phase_name = str(phase["name"])
        _configure_phase(model, phase_name)
        optimizer, group_summary = _build_optimizer(model, optimization)
        phase_step_start = start_phase_step if phase_index == start_phase else 0
        best_macro_f1 = -math.inf
        best_path = output_dir / f"phase_{phase_index + 1}_{phase_name}_best.pt"
        last_path = output_dir / f"phase_{phase_index + 1}_{phase_name}_last.pt"
        if (
            resume_payload is not None
            and phase_index == start_phase
            and phase_step_start > 0
        ):
            optimizer.load_state_dict(resume_payload["optimizer"])
            best_macro_f1 = float(
                resume_payload["metadata"].get("best_validation_macro_f1", -math.inf)
            )
            load_checkpoint(
                resume_path, model, optimizer, map_location=device, restore_rng=True
            )
        logger.log(
            "phase_started",
            phase_index=phase_index,
            phase=phase_name,
            phase_step_start=phase_step_start,
            optimizer_groups=group_summary,
        )
        losses: list[float] = []
        validation_records: list[dict[str, Any]] = []
        total_phase_steps = int(phase["steps"])
        for phase_step in range(phase_step_start + 1, total_phase_steps + 1):
            patches, targets, boundary_mask = _deterministic_training_batch(
                train_dataset,
                batch_size=int(config["dataset"]["batch_size"]),
                seed=int(config["project"]["seed"]),
                phase_index=phase_index,
                phase_step=phase_step,
            )
            patches = _apply_training_augmentation(
                patches,
                optimization.get("training_augmentation"),
                seed=int(config["project"]["seed"]),
                phase_index=phase_index,
                phase_step=phase_step,
            )
            patches = patches.to(device)
            targets = targets.to(device)
            boundary_mask = boundary_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            terms = _training_objective(
                model,
                phase_name,
                phase,
                patches,
                targets,
                boundary_mask,
                wavelengths,
                semantic,
                variant=str(config["model"].get("ablation_variant", "a7")),
                physical_control=str(
                    config["model"].get("physical_control", "exact")
                ),
                index_support_mode=str(
                    config["model"].get("index_support_mode", "exact")
                ),
                phase_step=phase_step,
                matched_ablation_losses=matched_ablation_losses,
            )
            terms["loss"].backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                float(optimization["gradient_clip_norm"]),
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("Non-finite Stage 9 gradient")
            optimizer.step()
            global_step += 1
            loss_value = float(terms["loss"].detach().cpu())
            losses.append(loss_value)
            logger.log(
                "train_step",
                phase_index=phase_index,
                phase=phase_name,
                phase_step=phase_step,
                global_step=global_step,
                gradient_norm_before_clip=float(gradient_norm.detach().cpu()),
                counterfactual_control=(
                    _counterfactual_control(phase, phase_step)
                    if float(
                        phase.get("loss_weights", {}).get("counterfactual", 0.0)
                    )
                    > 0.0
                    else None
                ),
                **{
                    name: float(value.detach().cpu())
                    for name, value in terms.items()
                },
            )
            checkpoint_metadata = {
                **metadata_base,
                "phase_index": phase_index,
                "phase": phase_name,
                "phase_step": phase_step,
                "best_validation_macro_f1": (
                    None if fixed_endpoint else best_macro_f1
                ),
                "optimizer_groups": group_summary,
            }
            if phase_step % int(optimization["checkpoint_interval"]) == 0:
                save_checkpoint(
                    last_path, model, optimizer, global_step, checkpoint_metadata
                )
            validation_due = (
                not fixed_endpoint
                and validation_loader is not None
                and (
                    phase_step % int(phase["validation_interval"]) == 0
                    or phase_step == total_phase_steps
                )
            )
            if validation_due:
                if validation_flags is None:
                    raise AssertionError("Validation flags unexpectedly missing")
                validation = _validate(
                    model,
                    phase_name,
                    validation_loader,
                    validation_flags,
                    scene.num_classes,
                    wavelengths,
                    semantic,
                    variant=str(config["model"].get("ablation_variant", "a7")),
                    physical_control=str(
                        config["model"].get("physical_control", "exact")
                    ),
                    index_support_mode=str(
                        config["model"].get("index_support_mode", "exact")
                    ),
                    matched_ablation_losses=matched_ablation_losses,
                )
                validation["phase_step"] = phase_step
                validation["global_step"] = global_step
                validation_records.append(validation)
                logger.log(
                    "validation",
                    phase_index=phase_index,
                    phase=phase_name,
                    **validation,
                )
                macro_f1 = float(validation["macro_f1"])
                if macro_f1 > best_macro_f1:
                    best_macro_f1 = macro_f1
                    checkpoint_metadata["best_validation_macro_f1"] = best_macro_f1
                    save_checkpoint(
                        best_path,
                        model,
                        optimizer,
                        global_step,
                        checkpoint_metadata,
                    )
                checkpoint_metadata["best_validation_macro_f1"] = best_macro_f1
                save_checkpoint(
                    last_path, model, optimizer, global_step, checkpoint_metadata
                )
        if total_phase_steps > phase_step_start:
            checkpoint_metadata["best_validation_macro_f1"] = (
                None if fixed_endpoint else best_macro_f1
            )
            save_checkpoint(
                last_path, model, optimizer, global_step, checkpoint_metadata
            )
        phase_report = {
            "phase_index": phase_index,
            "phase": phase_name,
            "steps": total_phase_steps,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "minimum_loss": min(losses) if losses else None,
            "best_validation_macro_f1": (
                None if fixed_endpoint else best_macro_f1
            ),
            "validations": validation_records,
            "best_checkpoint": (
                None if fixed_endpoint else str(best_path.relative_to(PROJECT_ROOT))
            ),
            "best_checkpoint_sha256": (
                None if fixed_endpoint else sha256_file(best_path)
            ),
            "last_checkpoint": str(last_path.relative_to(PROJECT_ROOT)),
            "last_checkpoint_sha256": sha256_file(last_path),
            "optimizer_groups": group_summary,
        }
        phase_reports.append(phase_report)
        logger.log("phase_completed", **phase_report)
        if config["project"].get("stop_after_phase") == phase_name:
            break
        start_phase_step = 0
        resume_payload = None

    custom_holdout = hasattr(split, "holdout_sha256")
    report = {
        "status": "passed",
        "scientific_result": False,
        "scope": (
            f"Custom nested spatial holdout {selection.k}-shot fixed-end training"
            if custom_holdout
            else (
                f"Stage 9 split-{split.split_index} {selection.k}-shot "
                "training pilot before paired G4"
            )
        ),
        "test_set_touched": False,
        "dataset": "toulouse",
        "ablation_variant": config["model"].get("ablation_variant", "a7"),
        "component_variant": config["model"].get(
            "component_variant", "legacy_ladder"
        ),
        "physical_control": config["model"].get("physical_control", "exact"),
        "protocol": candidates.protocol,
        "split_index": None if custom_holdout else split.split_index,
        "model_seed": int(config["project"]["seed"]),
        "patch_size": split.patch_size,
        "source_official_split_index": (
            split.source_split_index if custom_holdout else split.split_index
        ),
        "not_an_official_split": custom_holdout,
        "checkpoint_selection": (
            "fixed_phase_endpoint" if fixed_endpoint else "validation_macro_f1"
        ),
        "validation_during_training": not fixed_endpoint,
        "shots_per_class": selection.k,
        "training_samples": len(train_dataset),
        "validation_samples": (
            0 if validation_dataset is None else len(validation_dataset)
        ),
        "global_steps": global_step,
        "stopped_after_phase": config["project"].get("stop_after_phase"),
        "phases": phase_reports,
        "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(device)
        / (1024 * 1024),
        "metadata": metadata_base,
        "log": str(log_path.relative_to(PROJECT_ROOT)),
        "log_sha256": sha256_file(log_path),
    }
    final_validation = None
    for phase_record in reversed(phase_reports):
        if phase_record.get("validations"):
            final_validation = phase_record["validations"][-1]
            break
    if final_validation is not None:
        report["metrics"] = {
            "overall_accuracy": final_validation["overall_accuracy"],
            "average_accuracy": final_validation["average_accuracy"],
            "macro_f1": final_validation["macro_f1"],
            "kappa": final_validation["kappa"],
            "boundary_macro_f1": final_validation["boundary_macro_f1"],
            "interior_macro_f1": final_validation["interior_macro_f1"],
            "boundary_minus_interior_macro_f1": final_validation[
                "boundary_minus_interior_macro_f1"
            ],
            "per_class_accuracy": final_validation["per_class_accuracy"],
            "per_class_f1": final_validation["per_class_f1"],
            "sample_count": final_validation["sample_count"],
        }
        final_phase = next(
            phase for phase in reversed(phase_reports)
            if phase.get("validations")
        )
        report["checkpoint"] = final_phase["best_checkpoint"]
        report["checkpoint_sha256"] = final_phase["best_checkpoint_sha256"]
        report["training_steps"] = global_step
    report_path = PROJECT_ROOT / config["output"]["report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.log("run_completed", report=str(report_path.relative_to(PROJECT_ROOT)))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _configure_phase(model: nn.Module, phase_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if phase_name == "visual_warmup":
        model.visual_branch.requires_grad_(True)
    elif phase_name == "wavelength_semantic_alignment":
        for module in (
            model.visual_branch,
            model.spectral_branch,
            model.knowledge_encoder,
            model.branch_fusion,
            model.visual_head,
            model.prototype_projection,
        ):
            module.requires_grad_(True)
        if getattr(model, "empirical_anchor_projection", None) is not None:
            model.empirical_anchor_projection.requires_grad_(True)
            if model.empirical_anchor_residual_scale is not None:
                model.empirical_anchor_residual_scale.requires_grad_(True)
        # These zero-initialized residual paths are trainable module
        # parameters, not part of the containers above.  Leaving them frozen
        # would keep A7 semantic and boundary contributions identically zero
        # throughout the alignment phase.
        for name in (
            "semantic_residual_scale",
            "boundary_router_residual_scale",
            "class_evidence_residual_scale",
            "physical_group_residual_scale",
        ):
            parameter = getattr(model, name, None)
            if parameter is not None:
                parameter.requires_grad_(True)
        model.spectral_branch.evidence_head.requires_grad_(False)
    elif phase_name == "evidence_boundary_calibration":
        model.requires_grad_(True)
    else:
        raise ValueError(f"Unknown Stage 9 phase: {phase_name}")


def _build_optimizer(
    model: nn.Module, optimization: dict[str, Any]
) -> tuple[torch.optim.Optimizer, list[dict[str, Any]]]:
    backbone_names = (
        "visual_branch.",
        "spectral_branch.tokenizer.",
        "spectral_branch.scan_blocks.",
        "spectral_branch.final_normalization.",
    )
    backbone = []
    new_modules = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (backbone if name.startswith(backbone_names) else new_modules).append(parameter)
    groups = []
    summary = []
    if backbone:
        groups.append(
            {
                "params": backbone,
                "lr": float(optimization["backbone_learning_rate"]),
            }
        )
        summary.append(
            {
                "name": "backbone",
                "learning_rate": float(optimization["backbone_learning_rate"]),
                "parameter_count": sum(parameter.numel() for parameter in backbone),
            }
        )
    if new_modules:
        groups.append(
            {
                "params": new_modules,
                "lr": float(optimization["new_module_learning_rate"]),
            }
        )
        summary.append(
            {
                "name": "new_modules",
                "learning_rate": float(optimization["new_module_learning_rate"]),
                "parameter_count": sum(parameter.numel() for parameter in new_modules),
            }
        )
    if not groups:
        raise ValueError("Stage 9 phase has no trainable parameters")
    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=float(optimization["weight_decay"]),
        foreach=False,
        fused=False,
    )
    return optimizer, summary


def _deterministic_training_batch(
    dataset: Dataset,
    *,
    batch_size: int,
    seed: int,
    phase_index: int,
    phase_step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batches_per_epoch = math.ceil(len(dataset) / batch_size)
    epoch = (phase_step - 1) // batches_per_epoch
    offset = (phase_step - 1) % batches_per_epoch
    generator = torch.Generator().manual_seed(seed + phase_index * 1_000_000 + epoch)
    permutation = torch.randperm(len(dataset), generator=generator)
    indices = permutation[offset * batch_size : (offset + 1) * batch_size]
    samples = [dataset[int(index)] for index in indices]
    return (
        torch.stack([sample[0] for sample in samples]),
        torch.stack([sample[1] for sample in samples]),
        torch.stack([sample[3] for sample in samples]),
    )


def _apply_training_augmentation(
    patches: torch.Tensor,
    settings: Any,
    *,
    seed: int,
    phase_index: int,
    phase_step: int,
) -> torch.Tensor:
    """Apply deterministic train-only smooth spectral and dihedral jitter."""
    if settings is None:
        return patches
    if not isinstance(settings, dict):
        raise TypeError("optimization.training_augmentation must be a mapping")
    augmented = patches.clone()
    generator = torch.Generator(device="cpu").manual_seed(
        seed + 7_000_000 + phase_index * 1_000_000 + phase_step
    )
    spectral_std = float(settings.get("spectral_smooth_std", 0.0))
    offset_std = float(settings.get("spectral_offset_std", 0.0))
    if spectral_std > 0 or offset_std > 0:
        batch, bands = augmented.shape[:2]
        position = torch.linspace(
            -1.0, 1.0, bands, dtype=augmented.dtype
        ).view(1, bands, 1, 1)
        coefficients = torch.randn(
            (batch, 3, 1, 1), generator=generator, dtype=augmented.dtype
        )
        smooth = (
            coefficients[:, 0:1]
            + coefficients[:, 1:2] * position
            + coefficients[:, 2:3] * (position.square() - 1.0 / 3.0)
        )
        gain = 1.0 + spectral_std * smooth
        offset = offset_std * torch.randn(
            (batch, 1, 1, 1), generator=generator, dtype=augmented.dtype
        )
        augmented = augmented * gain + offset
    if bool(settings.get("spatial_dihedral", False)):
        transformed = []
        rotations = torch.randint(
            0, 4, (augmented.shape[0],), generator=generator
        )
        flips = torch.randint(
            0, 2, (augmented.shape[0],), generator=generator
        )
        for item, rotation, flip in zip(augmented, rotations, flips):
            value = torch.rot90(item, int(rotation), dims=(-2, -1))
            if int(flip):
                value = torch.flip(value, dims=(-1,))
            transformed.append(value)
        augmented = torch.stack(transformed)
    return augmented


def _training_objective(
    model: nn.Module,
    phase_name: str,
    phase: dict[str, Any],
    patches: torch.Tensor,
    targets: torch.Tensor,
    boundary_mask: torch.Tensor,
    wavelengths: torch.Tensor,
    semantic: dict[str, Any],
    *,
    variant: str = "a7",
    physical_control: str = "exact",
    index_support_mode: str = "exact",
    phase_step: int = 1,
    matched_ablation_losses: bool = False,
) -> dict[str, torch.Tensor]:
    if phase_name == "visual_warmup" or (
        variant == "a0" and not matched_ablation_losses
    ):
        visual = model.visual_forward(patches)
        classification = F.cross_entropy(visual.preliminary_logits, targets)
        zero = classification * 0.0
        return {
            "loss": classification,
            "classification": classification,
            "attribute": zero,
            "evidence": zero,
            "margin": zero,
            "boundary": zero,
            "prototype": zero,
            "counterfactual": zero,
        }
    stage = (
        "alignment"
        if phase_name == "wavelength_semantic_alignment"
        else "full"
    )
    forward_control = _physical_control_arguments(
        physical_control,
        wavelengths,
        semantic,
        patches.device,
        index_support_mode=index_support_mode,
    )
    loss_variant = "a7" if matched_ablation_losses else variant
    semantic_arguments = _semantic_arguments(
        loss_variant, forward_control["semantic"]
    )
    output = model(
        patches,
        **forward_control["spectral"],
        semantic_stage=stage,
        **semantic_arguments,
    )
    objective = parallel_physem_loss(
        output,
        targets,
        weights=_ablation_loss_weights(loss_variant, phase["loss_weights"]),
        boundary_mask=boundary_mask,
        distinct_evidence_negatives=bool(
            getattr(model, "distinct_evidence_negatives", False)
        ),
    )
    counterfactual = objective.loss * 0.0
    counterfactual_weight = float(
        phase.get("loss_weights", {}).get("counterfactual", 0.0)
    )
    if counterfactual_weight > 0.0:
        if physical_control != "exact":
            raise ValueError(
                "physical counterfactual training requires exact main control"
            )
        counter_control = _counterfactual_control(phase, phase_step)
        counter_arguments = _physical_control_arguments(
            counter_control, wavelengths, semantic, patches.device
        )
        counter_output = model(
            patches,
            **counter_arguments["spectral"],
            semantic_stage=stage,
            **_semantic_arguments(loss_variant, counter_arguments["semantic"]),
        )
        margin = float(phase.get("counterfactual_margin", 0.05))
        counterfactual = _paired_true_class_margin_loss(
            output.logits,
            counter_output.logits,
            targets,
            margin=margin,
        )
    result = {
        name: getattr(objective, name)
        for name in (
            "loss",
            "classification",
            "attribute",
            "evidence",
            "margin",
            "boundary",
            "prototype",
        )
    }
    result["counterfactual"] = counterfactual
    result["loss"] = objective.loss + counterfactual_weight * counterfactual
    return result


def _counterfactual_control(phase: dict[str, Any], phase_step: int) -> str:
    controls = tuple(phase.get("counterfactual_controls", COUNTERFACTUAL_CONTROLS))
    if not controls or any(control not in COUNTERFACTUAL_CONTROLS for control in controls):
        raise ValueError("counterfactual_controls contain an unsupported control")
    if phase_step < 1:
        raise ValueError("phase_step must be positive")
    return controls[(phase_step - 1) % len(controls)]


def _paired_true_class_margin_loss(
    exact_logits: torch.Tensor,
    counterfactual_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    """Prefer exact physical evidence over one corrupted metadata control."""
    if exact_logits.shape != counterfactual_logits.shape:
        raise ValueError("exact and counterfactual logits must have equal shape")
    if targets.shape != (exact_logits.shape[0],):
        raise ValueError("counterfactual targets must align with the batch")
    if margin < 0:
        raise ValueError("counterfactual margin must be non-negative")
    target_ids = targets.long().unsqueeze(-1)
    exact = F.log_softmax(exact_logits, dim=-1).gather(1, target_ids).squeeze(1)
    counterfactual = F.log_softmax(
        counterfactual_logits, dim=-1
    ).gather(1, target_ids).squeeze(1)
    return F.relu(margin - exact + counterfactual).mean()


@torch.inference_mode()
def _validate(
    model: nn.Module,
    phase_name: str,
    loader: DataLoader,
    boundary_flags: np.ndarray,
    num_classes: int,
    wavelengths: torch.Tensor,
    semantic: dict[str, Any],
    *,
    variant: str = "a7",
    physical_control: str = "exact",
    index_support_mode: str = "exact",
    patch_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    matched_ablation_losses: bool = False,
) -> dict[str, Any]:
    model.eval()
    predictions = []
    targets_all = []
    for patches, targets, _ in loader:
        patches = patches.to(wavelengths.device, non_blocking=True)
        if patch_transform is not None:
            transformed = patch_transform(patches)
            if not isinstance(transformed, torch.Tensor):
                raise TypeError("patch_transform must return a torch.Tensor")
            if transformed.shape != patches.shape:
                raise ValueError("patch_transform must preserve the patch shape")
            if transformed.device != patches.device:
                raise ValueError("patch_transform must preserve the patch device")
            if transformed.dtype != patches.dtype:
                raise ValueError("patch_transform must preserve the patch dtype")
            patches = transformed
        if phase_name == "visual_warmup" or (
            variant == "a0" and not matched_ablation_losses
        ):
            logits = model.visual_forward(patches).preliminary_logits
        else:
            stage = (
                "alignment"
                if phase_name == "wavelength_semantic_alignment"
                else "full"
            )
            forward_control = _physical_control_arguments(
                physical_control,
                wavelengths,
                semantic,
                patches.device,
                index_support_mode=index_support_mode,
            )
            semantic_variant = "a7" if matched_ablation_losses else variant
            logits = model(
                patches,
                **forward_control["spectral"],
                semantic_stage=stage,
                **_semantic_arguments(semantic_variant, forward_control["semantic"]),
            ).logits
        predictions.append(logits.argmax(dim=-1).cpu().numpy())
        targets_all.append(targets.numpy())
    predicted = np.concatenate(predictions).astype(np.int64, copy=False)
    actual = np.concatenate(targets_all).astype(np.int64, copy=False)
    overall = classification_report(predicted, actual, num_classes=num_classes)
    boundary = boundary_classification_report(
        predicted,
        actual,
        boundary_flags,
        num_classes=num_classes,
    )
    model.train()
    return {
        "overall_accuracy": overall.overall_accuracy,
        "average_accuracy": overall.average_accuracy,
        "macro_f1": overall.macro_f1,
        "kappa": overall.kappa,
        "boundary_macro_f1": boundary.boundary.macro_f1,
        "interior_macro_f1": boundary.interior.macro_f1,
        "boundary_minus_interior_macro_f1": (
            boundary.boundary_minus_interior_macro_f1
        ),
        "per_class_accuracy": list(overall.per_class_accuracy),
        "per_class_f1": list(overall.per_class_f1),
        "sample_count": overall.sample_count,
    }


def _validate_config(config: Any) -> None:
    if not isinstance(config, dict):
        raise TypeError("Stage 9 config must be a mapping")
    if config.get("project", {}).get("scientific_result") is not False:
        raise ValueError("Stage 9 pilot cannot claim a scientific result")
    candidate_protocol = config.get("dataset", {}).get("candidate_protocol")
    if candidate_protocol not in {
        "official_train_plus_buffered_pool",
        "custom_nested_spatial_block_train_pool_v1",
    }:
        raise ValueError("Stage 9 requires an audited Toulouse training protocol")
    optimization = config.get("optimization", {})
    confidence_mode = str(
        config.get("knowledge", {}).get("confidence_mode", "curated")
    )
    if confidence_mode not in {"curated", "uniform"}:
        raise ValueError("knowledge.confidence_mode must be curated or uniform")
    variant = str(config.get("model", {}).get("ablation_variant", "a7"))
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"ablation_variant must be one of {ABLATION_VARIANTS}")
    physical_control = str(config.get("model", {}).get("physical_control", "exact"))
    if physical_control not in PHYSICAL_CONTROLS:
        raise ValueError(f"physical_control must be one of {PHYSICAL_CONTROLS}")
    index_support_mode = str(
        config.get("model", {}).get("index_support_mode", "exact")
    )
    if index_support_mode not in {"exact", "uniform_proxy"}:
        raise ValueError("model.index_support_mode must be exact or uniform_proxy")
    agss_feature_scale = float(
        config.get("model", {}).get("agss_feature_scale", 0.0)
    )
    if not 0.0 <= agss_feature_scale <= 1.0:
        raise ValueError("model.agss_feature_scale must lie in [0,1]")
    backbone_lr = float(optimization.get("backbone_learning_rate", 0.0))
    new_lr = float(optimization.get("new_module_learning_rate", 0.0))
    if not 0.0 < backbone_lr < new_lr:
        raise ValueError("Stage 9 requires 0 < backbone LR < new-module LR")
    phases = optimization.get("phases")
    expected_names = [
        "visual_warmup",
        "wavelength_semantic_alignment",
        "evidence_boundary_calibration",
    ]
    if not isinstance(phases, list) or [phase.get("name") for phase in phases] != expected_names:
        raise ValueError("Stage 9 requires the frozen A/B/C phase order")
    expected_weights = (
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (0.2, 0.0, 0.0, 0.0, 0.1),
        (0.2, 0.05, 0.05, 0.2, 0.1),
    )
    for phase, expected in zip(phases, expected_weights):
        if int(phase.get("steps", 0)) < 1 or int(phase.get("validation_interval", 0)) < 1:
            raise ValueError("Every Stage 9 phase needs positive steps/validation interval")
        weights = phase.get("loss_weights", {})
        observed = tuple(
            float(weights.get(name, -1))
            for name in ("attribute", "evidence", "margin", "boundary", "prototype")
        )
        if observed != expected:
            raise ValueError(f"Unexpected loss schedule for {phase['name']}")
        counterfactual_weight = float(
            phase.get("loss_weights", {}).get("counterfactual", 0.0)
        )
        if not 0.0 <= counterfactual_weight <= 1.0:
            raise ValueError("counterfactual loss weight must lie in [0,1]")
        if phase.get("name") == "visual_warmup" and counterfactual_weight != 0.0:
            raise ValueError("visual warmup cannot use physical counterfactual loss")
        if counterfactual_weight > 0.0:
            margin = float(phase.get("counterfactual_margin", 0.05))
            if not 0.0 <= margin <= 1.0:
                raise ValueError("counterfactual margin must lie in [0,1]")
            _counterfactual_control(phase, 1)
            if physical_control != "exact":
                raise ValueError(
                    "physical counterfactual training requires exact control"
                )
    augmentation = optimization.get("training_augmentation")
    if augmentation is not None:
        if not isinstance(augmentation, dict):
            raise TypeError("training_augmentation must be a mapping")
        allowed = {
            "spectral_smooth_std",
            "spectral_offset_std",
            "spatial_dihedral",
        }
        if set(augmentation) - allowed:
            raise ValueError("training_augmentation contains unknown fields")
        for name in ("spectral_smooth_std", "spectral_offset_std"):
            value = float(augmentation.get(name, 0.0))
            if not 0.0 <= value <= 0.5:
                raise ValueError(f"{name} must lie in [0, 0.5]")
        if not isinstance(augmentation.get("spatial_dihedral", False), bool):
            raise TypeError("spatial_dihedral must be boolean")


def _apply_cli_overrides(config: Any, args: argparse.Namespace) -> None:
    if not isinstance(config, dict):
        raise TypeError("Stage 9 config must be a mapping")
    overrides: dict[str, Any] = {}
    if args.model_seed is not None:
        if args.model_seed < 0:
            raise ValueError("--model-seed must be non-negative")
        config["project"]["seed"] = args.model_seed
        overrides["model_seed"] = args.model_seed
    if args.split_index is not None:
        if args.split_index not in range(1, 9):
            raise ValueError("--split-index must be in 1..8")
        config["dataset"]["split_index"] = args.split_index
        overrides["split_index"] = args.split_index
    if args.shots_per_class is not None:
        config["dataset"]["shots_per_class"] = args.shots_per_class
        overrides["shots_per_class"] = args.shots_per_class
    if args.stop_after_phase is not None:
        config["project"]["stop_after_phase"] = args.stop_after_phase
        overrides["stop_after_phase"] = args.stop_after_phase
    if args.ablation_variant is not None:
        _apply_ablation_variant(config["model"], args.ablation_variant)
        overrides["ablation_variant"] = args.ablation_variant
    if getattr(args, "component_variant", None) is not None:
        _apply_component_variant(config["model"], args.component_variant)
        overrides["component_variant"] = args.component_variant
    semantic_fusion_mode = getattr(args, "semantic_fusion_mode", None)
    if semantic_fusion_mode is not None:
        config["model"]["semantic_fusion_mode"] = semantic_fusion_mode
        overrides["semantic_fusion_mode"] = semantic_fusion_mode
    fusion_alpha = getattr(args, "fusion_alpha", None)
    if fusion_alpha is not None:
        value = float(fusion_alpha)
        if not 0.0 <= value <= 1.0:
            raise ValueError("--fusion-alpha must lie in [0,1]")
        config["model"]["fusion_alpha"] = value
        overrides["fusion_alpha"] = value
    semantic_temperature = getattr(args, "semantic_temperature", None)
    if semantic_temperature is not None:
        value = float(semantic_temperature)
        if value <= 0.0:
            raise ValueError("--semantic-temperature must be positive")
        config["model"]["semantic_temperature"] = value
        overrides["semantic_temperature"] = value
    agss_eta = getattr(args, "agss_eta", None)
    if agss_eta is not None:
        value = float(agss_eta)
        if value < 0.0:
            raise ValueError("--agss-eta must be non-negative")
        config["model"]["agss_eta"] = value
        overrides["agss_eta"] = value
    agss_gamma = getattr(args, "agss_gamma", None)
    if agss_gamma is not None:
        value = float(agss_gamma)
        if value < 0.0:
            raise ValueError("--agss-gamma must be non-negative")
        config["model"]["agss_gamma"] = value
        overrides["agss_gamma"] = value
    agss_gate_mode = getattr(args, "agss_gate_mode", None)
    if agss_gate_mode is not None:
        config["model"]["agss_gate_mode"] = agss_gate_mode
        overrides["agss_gate_mode"] = agss_gate_mode
    agss_feature_scale = getattr(args, "agss_feature_scale", None)
    if agss_feature_scale is not None:
        value = float(agss_feature_scale)
        if not 0.0 <= value <= 1.0:
            raise ValueError("--agss-feature-scale must lie in [0,1]")
        config["model"]["agss_feature_scale"] = value
        overrides["agss_feature_scale"] = value
    index_support_mode = getattr(args, "index_support_mode", None)
    if index_support_mode is not None:
        config["model"]["index_support_mode"] = index_support_mode
        overrides["index_support_mode"] = index_support_mode
    if args.physical_control is not None:
        config["model"]["physical_control"] = args.physical_control
        overrides["physical_control"] = args.physical_control
    if getattr(args, "disable_band_position", False):
        config["model"]["use_band_position"] = False
        overrides["use_band_position"] = False
    if getattr(args, "enable_band_position", False):
        config["model"]["use_band_position"] = True
        overrides["use_band_position"] = True
    counterfactual_weight = getattr(args, "counterfactual_weight", None)
    if counterfactual_weight is not None:
        weight = float(counterfactual_weight)
        if not 0.0 <= weight <= 1.0:
            raise ValueError("--counterfactual-weight must lie in [0,1]")
        for phase in config["optimization"]["phases"]:
            if phase["name"] != "visual_warmup":
                phase["loss_weights"]["counterfactual"] = weight
        overrides["counterfactual_weight"] = weight
    counterfactual_margin = getattr(args, "counterfactual_margin", None)
    if counterfactual_margin is not None:
        margin = float(counterfactual_margin)
        if not 0.0 <= margin <= 1.0:
            raise ValueError("--counterfactual-margin must lie in [0,1]")
        for phase in config["optimization"]["phases"]:
            if phase["name"] != "visual_warmup":
                phase["counterfactual_margin"] = margin
        overrides["counterfactual_margin"] = margin
    if getattr(args, "matched_ablation_losses", False):
        config["project"]["matched_ablation_losses"] = True
        config["project"]["scientific_result"] = False
        overrides["matched_ablation_losses"] = True
    if getattr(args, "disable_agss", False):
        config["model"]["enable_agss"] = False
        overrides["enable_agss"] = False
    if args.enable_class_evidence_fusion:
        config["model"]["enable_class_evidence_fusion"] = True
        config["project"]["scientific_result"] = False
        overrides["enable_class_evidence_fusion"] = True
    if args.distinct_evidence_negatives:
        config["model"]["distinct_evidence_negatives"] = True
        config["project"]["scientific_result"] = False
        overrides["distinct_evidence_negatives"] = True
    if getattr(args, "visual_context_branch", None) is not None:
        branch = int(args.visual_context_branch)
        masks = {1: [True, False, False], 3: [False, True, False], 5: [False, False, True]}
        config["model"]["visual_context_branch_mask"] = masks[branch]
        config["project"]["t14_scale_control"] = f"s{branch}"
        overrides["visual_context_branch"] = branch
    if args.patch_size is not None:
        if args.patch_size < 1 or args.patch_size % 2 == 0:
            raise ValueError("--patch-size must be a positive odd integer")
        config["dataset"]["patch_size"] = args.patch_size
        overrides["patch_size"] = args.patch_size
    if args.split_artifact_root is not None:
        value = args.split_artifact_root
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("--split-artifact-root must stay within the project")
        config["dataset"]["split_artifact_root"] = str(value)
        overrides["split_artifact_root"] = str(value)
    if args.candidate_protocol is not None:
        config["dataset"]["candidate_protocol"] = args.candidate_protocol
        overrides["candidate_protocol"] = args.candidate_protocol
    if args.visual_pca_artifact is not None:
        value = args.visual_pca_artifact
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("--visual-pca-artifact must stay within the project")
        artifact = (PROJECT_ROOT / value).resolve()
        artifact.relative_to(PROJECT_ROOT)
        if not artifact.is_file():
            raise FileNotFoundError(f"PCA artifact not found: {artifact}")
        projection = config.setdefault("model", {}).setdefault("visual_projection", {})
        projection["mode"] = "train_center_pca"
        projection["artifact"] = str(value)
        projection["artifact_sha256"] = sha256_file(artifact)
        projection["components"] = 64
        overrides["visual_pca_artifact"] = str(value)
    if args.empirical_anchor_artifact is not None:
        value = args.empirical_anchor_artifact
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("--empirical-anchor-artifact must stay within the project")
        artifact = (PROJECT_ROOT / value).resolve()
        artifact.relative_to(PROJECT_ROOT)
        if not artifact.is_file():
            raise FileNotFoundError(f"Empirical anchor artifact not found: {artifact}")
        anchor = config.setdefault("model", {}).setdefault("empirical_anchor", {})
        anchor["mode"] = "train_center_mean_standardized"
        anchor["artifact"] = str(value)
        anchor["artifact_sha256"] = sha256_file(artifact)
        overrides["empirical_anchor_artifact"] = str(value)
    if args.device is not None:
        if args.device not in {f"cuda:{index}" for index in range(8)}:
            raise ValueError("--device must identify one of cuda:0 through cuda:7")
        config["optimization"]["device"] = args.device
        overrides["device"] = args.device
    for option, attribute, key in (
        ("--output-directory", "output_directory", "directory"),
        ("--log", "log", "log"),
        ("--report", "report", "report"),
    ):
        value = getattr(args, attribute)
        if value is None:
            continue
        if value.is_absolute() or ".." in value.parts:
            raise ValueError(f"{option} must stay within the project directory")
        config["output"][key] = str(value)
        overrides[key] = str(value)
    if overrides:
        config["project"]["cli_overrides"] = overrides


def _apply_ablation_variant(model: dict[str, Any], variant: str) -> None:
    """Set only the independent architecture switches for one frozen ladder row."""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant}")
    index = int(variant[1:])
    model["ablation_variant"] = variant
    model["enable_agss"] = index >= 3
    model["enable_semantic_fusion"] = index >= 4
    model["enable_semantic_boundary_router"] = index >= 5
    # A6 is the explicit-head side branch. A7 is the selected full recipe:
    # semantic routing plus physical evidence losses without the harmful head.
    model["explicit_boundary_head"] = index == 6
    model["semantic_fusion_mode"] = "zero_init_residual" if index >= 4 else "fixed"
    model["boundary_router_fusion_mode"] = (
        "zero_init_residual" if index >= 5 else "replace"
    )


def _apply_component_variant(model: dict[str, Any], variant: str) -> None:
    """Configure one strict single-factor component identity.

    Unlike :func:`_apply_ablation_variant`, this function always starts from
    the complete A7 path and changes one forward switch only.  The wavelength
    control is an input-mode substitution with the same spectral branch, not
    the legacy visual-only A0 path.
    """
    if variant not in COMPONENT_VARIANTS:
        raise ValueError(f"Unknown strict component variant: {variant}")
    # Preserve optional strict-profile choices while still resetting all
    # legacy A7 switches to a known starting point.
    strict_semantic_mode = model.get(
        "strict_semantic_fusion_mode", "zero_init_residual"
    )
    strict_boundary_mode = model.get(
        "strict_boundary_router_fusion_mode", "zero_init_residual"
    )
    strict_explicit_boundary_head = bool(
        model.get("strict_explicit_boundary_head", False)
    )
    _apply_ablation_variant(model, "a7")
    model["component_variant"] = variant
    model["physical_control"] = "exact"
    model["index_support_mode"] = "exact"
    model["use_band_position"] = False
    model["enable_agss"] = True
    model["enable_semantic_fusion"] = True
    model["enable_semantic_boundary_router"] = True
    model["explicit_boundary_head"] = strict_explicit_boundary_head
    model["semantic_fusion_mode"] = strict_semantic_mode
    model["boundary_router_fusion_mode"] = strict_boundary_mode
    if variant == "no_wat":
        model["physical_control"] = "index_only"
        model["index_support_mode"] = "uniform_proxy"
    elif variant == "no_agss":
        model["enable_agss"] = False
    elif variant == "no_semantic_fusion":
        model["enable_semantic_fusion"] = False
    elif variant == "no_psb_msba":
        model["enable_semantic_boundary_router"] = False


def _semantic_arguments(
    variant: str, semantic: dict[str, Any]
) -> dict[str, Any]:
    """Return knowledge inputs only after the structured-support row is enabled."""
    if variant in {"a0", "a1"}:
        return {}
    return {
        "knowledge": semantic["knowledge"],
        "attribute_text_embeddings": semantic["attribute_embeddings"],
        "class_text_embeddings": semantic["class_embeddings"],
    }


def _ablation_loss_weights(
    variant: str, configured: dict[str, Any]
) -> PhySemLossWeights:
    """Mask auxiliary losses so each row adds only its declared contribution."""
    index = int(variant[1:])
    return PhySemLossWeights(
        classification=float(configured.get("classification", 1.0)),
        attribute=float(configured.get("attribute", 0.0)) if index >= 2 else 0.0,
        evidence=float(configured.get("evidence", 0.0)) if index >= 7 else 0.0,
        margin=float(configured.get("margin", 0.0)) if index >= 7 else 0.0,
        boundary=float(configured.get("boundary", 0.0)) if index >= 5 else 0.0,
        prototype=float(configured.get("prototype", 0.0)) if index >= 2 else 0.0,
    )


def _physical_control_arguments(
    control: str,
    wavelengths: torch.Tensor,
    semantic: dict[str, Any],
    device: torch.device,
    *,
    index_support_mode: str = "exact",
) -> dict[str, dict[str, Any]]:
    """Construct deterministic training/inference arguments for an E3 control."""
    if control not in PHYSICAL_CONTROLS:
        raise ValueError(f"Unknown physical control: {control}")
    if index_support_mode not in {"exact", "uniform_proxy"}:
        raise ValueError(f"Unknown index support mode: {index_support_mode}")
    controlled_semantic = semantic
    spectral: dict[str, Any]
    if control == "index_only":
        support_wavelengths = wavelengths
        if index_support_mode == "uniform_proxy":
            support_wavelengths = torch.linspace(
                wavelengths[0], wavelengths[-1], wavelengths.numel(),
                device=wavelengths.device, dtype=wavelengths.dtype,
            )
        spectral = {
            "wavelength_mode": "index_only",
            "support_wavelengths_nm": support_wavelengths,
        }
    elif control == "shuffled":
        generator = torch.Generator(device="cpu").manual_seed(
            SHUFFLED_WAVELENGTH_SEED
        )
        permutation = torch.randperm(wavelengths.numel(), generator=generator).to(device)
        spectral = {
            "wavelength_mode": "shuffled",
            "wavelengths_nm": wavelengths,
            "wavelength_permutation": permutation,
            "support_wavelengths_nm": wavelengths[permutation],
        }
    elif control == "constant":
        midpoint = 0.5 * (wavelengths[0] + wavelengths[-1])
        spectral = {
            "wavelength_mode": "constant",
            "wavelengths_nm": wavelengths,
            "support_wavelengths_nm": torch.full_like(wavelengths, midpoint),
        }
    else:
        spectral = {"wavelength_mode": "exact", "wavelengths_nm": wavelengths}
        if control == "exact" and index_support_mode == "uniform_proxy":
            # Keep measured tokenizer coordinates while independently replacing
            # the grid used by the knowledge encoder and spectral support. This
            # also affects class waveband patterns used by losses and PSB-MSBA;
            # it is not an AGSS-only intervention.
            spectral["support_wavelengths_nm"] = torch.linspace(
                wavelengths[0], wavelengths[-1], wavelengths.numel(),
                device=wavelengths.device, dtype=wavelengths.dtype,
            )

    if control == "shuffled_knowledge":
        knowledge = semantic["knowledge"]
        class_count = knowledge.num_classes
        if class_count < 2:
            raise ValueError("Shuffled knowledge requires at least two classes")
        # Move each internally consistent knowledge bundle to the next class.
        # Attribute content and all marginal distributions stay unchanged;
        # only the class--knowledge correspondence is deliberately broken.
        controlled_semantic = {
            **semantic,
            "knowledge": replace(
                knowledge,
                class_texts=knowledge.class_texts[-1:] + knowledge.class_texts[:-1],
                attribute_class_ids=(knowledge.attribute_class_ids + 1) % class_count,
                confusable_mask=torch.roll(
                    knowledge.confusable_mask, shifts=(1, 1), dims=(0, 1)
                ),
            ),
            "class_embeddings": torch.roll(
                semantic["class_embeddings"], shifts=1, dims=0
            ),
        }
    elif control == "dummy_knowledge":
        knowledge = semantic["knowledge"]
        attribute_count = int(knowledge.attribute_class_ids.numel())
        permutation = torch.arange(
            attribute_count - 1,
            -1,
            -1,
            device=knowledge.attribute_class_ids.device,
        )
        controlled_semantic = {
            **semantic,
            "knowledge": replace(
                knowledge,
                attribute_class_ids=(
                    knowledge.attribute_class_ids[permutation] + 1
                ) % knowledge.num_classes,
                attribute_ranges_nm=knowledge.attribute_ranges_nm[permutation],
                attribute_confidence=knowledge.attribute_confidence[permutation],
                response_type_ids=knowledge.response_type_ids[permutation],
                sensor_valid_attributes=knowledge.sensor_valid_attributes[permutation],
                confusable_mask=torch.roll(
                    knowledge.confusable_mask, shifts=(1, 1), dims=(0, 1)
                ),
            ),
            "attribute_embeddings": semantic["attribute_embeddings"][permutation],
            "class_embeddings": torch.roll(
                semantic["class_embeddings"], shifts=1, dims=0
            ),
        }
    elif control in {"attribute_swapped", "attribute_dissimilar"}:
        knowledge = semantic["knowledge"]
        if control == "attribute_swapped":
            class_map = torch.empty(
                knowledge.num_classes, dtype=torch.long,
                device=knowledge.confusable_mask.device
            )
            for class_id in range(knowledge.num_classes):
                candidates = torch.nonzero(
                    knowledge.confusable_mask[class_id], as_tuple=False
                ).flatten()
                if candidates.numel() == 0:
                    raise ValueError("Attribute swap requires a confusable class per class")
                class_map[class_id] = candidates[0]
        else:
            class_map = _most_dissimilar_class_map(knowledge, wavelengths)
        controlled_semantic = {
            **semantic,
            "knowledge": replace(
                knowledge,
                attribute_class_ids=class_map[knowledge.attribute_class_ids],
            ),
        }
    elif control == "wrong_interval":
        knowledge = semantic["knowledge"]
        low = float(wavelengths.min())
        high = float(wavelengths.max())
        ranges = knowledge.attribute_ranges_nm.to(device=wavelengths.device)
        wrong_ranges = torch.stack(
            (low + high - ranges[:, 1], low + high - ranges[:, 0]), dim=-1
        )
        controlled_semantic = {
            **semantic,
            "knowledge": replace(
                knowledge,
                attribute_ranges_nm=wrong_ranges.to(
                    device=knowledge.attribute_ranges_nm.device,
                    dtype=knowledge.attribute_ranges_nm.dtype,
                ),
            ),
        }
    return {"spectral": spectral, "semantic": controlled_semantic}


def _most_dissimilar_class_map(knowledge: Any, wavelengths: torch.Tensor) -> torch.Tensor:
    """Map each class to the least-similar frozen wavelength-support pattern."""
    ranges = knowledge.attribute_ranges_nm.to(device=wavelengths.device)
    valid = knowledge.sensor_valid_attributes.to(device=wavelengths.device)
    support = (
        torch.sigmoid((wavelengths[None, :] - ranges[:, 0, None]) / 10.0)
        * torch.sigmoid((ranges[:, 1, None] - wavelengths[None, :]) / 10.0)
        * valid[:, None].to(wavelengths.dtype)
    )
    patterns = wavelengths.new_zeros((knowledge.num_classes, wavelengths.numel()))
    weights = wavelengths.new_zeros((knowledge.num_classes, 1))
    confidence = knowledge.attribute_confidence.to(wavelengths.device) * valid
    ids = knowledge.attribute_class_ids.to(wavelengths.device)
    patterns.index_add_(0, ids, support * confidence[:, None])
    weights.index_add_(0, ids, confidence[:, None])
    patterns = patterns / weights.clamp_min(torch.finfo(patterns.dtype).tiny)
    patterns = torch.nn.functional.normalize(patterns, dim=-1)
    similarity = patterns @ patterns.transpose(0, 1)
    similarity.fill_diagonal_(torch.inf)
    return similarity.argmin(dim=-1).to(knowledge.attribute_class_ids.device)


if __name__ == "__main__":
    main()
