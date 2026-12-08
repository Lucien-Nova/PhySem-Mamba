from __future__ import annotations

import numpy as np
import torch

from physem.datasets import (
    PCATransformedPatchDataset, ZeroPaddedNormalizedPatchDataset,
    fit_train_only_standardizer, fit_train_center_pca,
)


def test_eager_padded_cube_pca_matches_per_patch_projection():
    rng = np.random.default_rng(48001)
    cube = rng.normal(size=(7, 8, 6)).astype(np.float32)
    coordinates = np.asarray([[0, 0], [3, 4], [6, 7]], dtype=np.int64)
    targets = np.asarray([0, 1, 2], dtype=np.int64)
    standardizer = fit_train_only_standardizer(
        cube, np.ones(cube.shape[:2], dtype=np.bool_)
    )
    centers = standardizer.transform(cube[coordinates[:, 0], coordinates[:, 1]])
    projection = fit_train_center_pca(centers, coordinates, n_components=3)

    def base():
        return ZeroPaddedNormalizedPatchDataset(
            cube, coordinates, targets, patch_size=5, standardizer=standardizer
        )

    legacy = PCATransformedPatchDataset(base(), projection)
    eager_train = PCATransformedPatchDataset(
        base(), projection, preproject_padded_cube=True
    )
    eager_test = PCATransformedPatchDataset(
        base(), projection,
        projected_padded_cube=eager_train.projected_padded_cube,
    )
    for index in range(len(legacy)):
        expected = legacy[index]
        for observed in (eager_train[index], eager_test[index]):
            assert torch.equal(observed[1], expected[1])
            assert torch.equal(observed[2], expected[2])
            assert torch.allclose(observed[0], expected[0], rtol=1e-6, atol=1e-6)
