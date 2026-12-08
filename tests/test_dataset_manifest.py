"""Stage 1 dataset manifest validation and checksum tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from physem.datasets import (
    DatasetManifest,
    ManifestValidationError,
    load_manifest,
    save_manifest,
    verify_raw_file_checksums,
)
from physem.utils.hashing import sha256_file


def _valid_payload() -> dict[str, object]:
    return {
        "dataset_name": "synthetic-audit-fixture",
        "source_url": "https://example.invalid/official-dataset-page",
        "raw_files": ["cube.bin", "cube.hdr", "labels.bin"],
        "checksums": {
            "cube.bin": "0" * 64,
            "cube.hdr": "1" * 64,
            "labels.bin": "2" * 64,
        },
        "cube_shape": [2, 3, 3],
        "num_classes": 2,
        "class_names": ["class-a", "class-b"],
        "wavelength_nm": [450.0, 550.0, 650.0],
        "fwhm_nm": [10.0, 10.0, 10.0],
        "removed_band_indices_original": [1],
        "value_type": "reflectance",
        "wavelength_trust_level": "A",
        "standard_splits": [],
        "license": "Research-only fixture",
        "verified_by": "unit-test",
        "verified_date": "2026-08-05",
    }


def test_manifest_round_trip_is_canonical(tmp_path: Path) -> None:
    manifest = DatasetManifest.from_dict(_valid_payload())
    path = save_manifest(manifest, tmp_path / "manifest.json")
    assert load_manifest(path) == manifest
    assert manifest.band_count == 3
    assert manifest.original_band_count == 4
    assert manifest.physical_experiments_enabled


def test_manifest_rejects_checksum_key_mismatch() -> None:
    payload = _valid_payload()
    payload["checksums"] = {"cube.bin": "0" * 64}
    with pytest.raises(ManifestValidationError, match="exactly match"):
        DatasetManifest.from_dict(payload)


def test_raw_file_checksum_verification(tmp_path: Path) -> None:
    for name, content in {
        "cube.bin": b"cube",
        "cube.hdr": b"header",
        "labels.bin": b"labels",
    }.items():
        (tmp_path / name).write_bytes(content)
    payload = _valid_payload()
    payload["checksums"] = {
        name: sha256_file(tmp_path / name) for name in payload["raw_files"]
    }
    manifest = DatasetManifest.from_dict(payload)
    observed = verify_raw_file_checksums(manifest, tmp_path)
    assert observed == payload["checksums"]

    (tmp_path / "cube.bin").write_bytes(b"tampered")
    with pytest.raises(ManifestValidationError, match="SHA256 mismatch"):
        verify_raw_file_checksums(manifest, tmp_path)
