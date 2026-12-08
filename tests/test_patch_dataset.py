"""Tests for lazy normalized patch extraction."""

from __future__ import annotations

import numpy as np

from physem.datasets import HyperspectralPatchDataset, fit_train_only_standardizer


def test_patch_dataset_returns_bhw_zero_based_target_and_coordinate() -> None:
    cube = np.arange(9 * 9 * 3, dtype=np.float32).reshape(9, 9, 3)
    labels = np.zeros((9, 9), dtype=np.uint8)
    labels[4, 4] = 2
    training_mask = np.zeros((9, 9), dtype=np.bool_)
    training_mask[2:7, 2:7] = True
    fitted = fit_train_only_standardizer(cube, training_mask)
    dataset = HyperspectralPatchDataset(
        cube,
        labels,
        [[4, 4]],
        patch_size=5,
        standardizer=fitted,
    )

    patch, target, coordinate = dataset[0]

    assert tuple(patch.shape) == (3, 5, 5)
    assert patch.dtype.is_floating_point
    assert target.item() == 1
    assert coordinate.tolist() == [4, 4]
