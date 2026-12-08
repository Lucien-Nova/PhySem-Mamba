"""Round-trip checks for audited train-center PCA artifacts."""

from __future__ import annotations

import numpy as np
import pytest

from physem.datasets import (
    fit_train_center_pca,
    load_train_center_pca,
    save_train_center_pca,
)


def test_train_center_pca_artifact_round_trip(tmp_path) -> None:
    spectra = np.arange(60, dtype=np.float64).reshape(10, 6)
    coordinates = np.column_stack((np.zeros(10, dtype=np.int64), np.arange(10)))
    projection = fit_train_center_pca(
        spectra, coordinates, n_components=4
    )
    path = save_train_center_pca(
        tmp_path / "projection.npz",
        projection,
        provenance={"split": 3, "test_set_touched": False},
    )
    loaded, provenance = load_train_center_pca(path)
    np.testing.assert_array_equal(loaded.mean, projection.mean)
    np.testing.assert_array_equal(loaded.components, projection.components)
    assert provenance["split"] == 3
    assert provenance["test_set_touched"] is False


def test_train_center_pca_artifact_rejects_incomplete_payload(tmp_path) -> None:
    path = tmp_path / "broken.npz"
    np.savez(path, mean=np.zeros(3))
    with pytest.raises(ValueError, match="fields"):
        load_train_center_pca(path)
