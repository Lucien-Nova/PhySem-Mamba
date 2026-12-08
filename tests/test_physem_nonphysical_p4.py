from pathlib import Path

import torch
import yaml

from scripts.train_p4 import _build_model


class Scene:
    shape_hwb = (10, 10, 12)
    num_classes = 4


class HongHuPcaScene:
    shape_hwb = (10, 10, 270)
    num_classes = 22


def test_nonphysical_physem_has_no_semantic_or_physical_logit_paths() -> None:
    config = yaml.safe_load(Path("configs/models/p4_pavia_university.yaml").read_text())
    config["hyperparameters"]["visual_scan_backend"] = "reference"
    config["hyperparameters"]["spectral_scan_backend"] = "reference"
    bands = config["hyperparameters"]["pca_components"]
    wrapper = _build_model(config, Scene(), 7, input_bands=bands)
    model = wrapper.model
    assert model.enable_agss is False
    assert model.enable_semantic_fusion is False
    assert model.enable_semantic_boundary_router is False
    assert model.enable_class_evidence_fusion is False
    assert model.physical_group_count == 0
    output = wrapper(torch.randn(2, bands, 7, 7))
    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()


def test_hybrid_passes_registered_dsformer_keep_ratio() -> None:
    config = yaml.safe_load(
        Path("configs/models/p1_honghu.yaml").read_text()
    )
    config["hyperparameters"]["visual_scan_backend"] = "reference"
    config["hyperparameters"]["spectral_scan_backend"] = "reference"
    wrapper = _build_model(
        config, HongHuPcaScene(), 15, input_bands=config["hyperparameters"]["pca_components"]
    )
    expert = wrapper.model.visual_branch.robust_expert
    assert expert.tsfa[0].attention.keep_ratio == config["hyperparameters"]["robust_keep_ratio"]
