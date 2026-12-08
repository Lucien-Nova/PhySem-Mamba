"""Strict Stage 1 dataset manifest parsing and authenticity checks."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

from physem.datasets.wavelength import retained_band_indices
from physem.utils.hashing import sha256_file


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_PHYSICAL_TRUST_LEVELS = frozenset({"A", "B"})
_ALLOWED_TRUST_LEVELS = frozenset({"A", "B", "C"})
_ALLOWED_VALUE_TYPES = frozenset({"radiance", "reflectance"})


class ManifestValidationError(ValueError):
    """Raised when a dataset manifest violates an auditable invariant."""


@dataclass(frozen=True)
class DatasetManifest:
    """Validated metadata for one final, preprocessed hyperspectral cube."""

    dataset_name: str
    source_url: str
    raw_files: tuple[str, ...]
    checksums: dict[str, str]
    cube_shape: tuple[int, int, int]
    num_classes: int
    class_names: tuple[str, ...]
    wavelength_nm: tuple[float, ...]
    fwhm_nm: tuple[float, ...] | None
    removed_band_indices_original: tuple[int, ...]
    value_type: str
    wavelength_trust_level: str
    standard_splits: tuple[str, ...]
    license: str
    verified_by: str
    verified_date: str

    @property
    def band_count(self) -> int:
        """Return the final number of spectral bands."""
        return self.cube_shape[-1]

    @property
    def original_band_count(self) -> int:
        """Return the implied band count before recorded band removal."""
        return self.band_count + len(self.removed_band_indices_original)

    @property
    def physical_experiments_enabled(self) -> bool:
        """Return whether real-wavelength physical experiments are permitted."""
        return self.wavelength_trust_level in _PHYSICAL_TRUST_LEVELS

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DatasetManifest":
        """Construct and validate a manifest from a JSON-compatible mapping."""
        if not isinstance(payload, dict):
            raise ManifestValidationError("Manifest root must be a JSON object")
        required = {
            "dataset_name",
            "source_url",
            "raw_files",
            "checksums",
            "cube_shape",
            "num_classes",
            "class_names",
            "wavelength_nm",
            "fwhm_nm",
            "removed_band_indices_original",
            "value_type",
            "wavelength_trust_level",
            "standard_splits",
            "license",
            "verified_by",
            "verified_date",
        }
        missing = sorted(required - payload.keys())
        unknown = sorted(payload.keys() - required)
        if missing:
            raise ManifestValidationError(f"Missing manifest fields: {missing}")
        if unknown:
            raise ManifestValidationError(f"Unknown manifest fields: {unknown}")

        try:
            manifest = cls(
                dataset_name=payload["dataset_name"],
                source_url=payload["source_url"],
                raw_files=tuple(payload["raw_files"]),
                checksums=dict(payload["checksums"]),
                cube_shape=tuple(payload["cube_shape"]),
                num_classes=payload["num_classes"],
                class_names=tuple(payload["class_names"]),
                wavelength_nm=tuple(payload["wavelength_nm"]),
                fwhm_nm=(
                    None if payload["fwhm_nm"] is None else tuple(payload["fwhm_nm"])
                ),
                removed_band_indices_original=tuple(
                    payload["removed_band_indices_original"]
                ),
                value_type=payload["value_type"],
                wavelength_trust_level=payload["wavelength_trust_level"],
                standard_splits=tuple(payload["standard_splits"]),
                license=payload["license"],
                verified_by=payload["verified_by"],
                verified_date=payload["verified_date"],
            )
        except (TypeError, ValueError) as error:
            raise ManifestValidationError(
                f"Manifest fields have invalid container types: {error}"
            ) from error
        manifest.validate()
        return manifest

    def validate(self) -> None:
        """Validate every Stage 1 invariant without a silent fallback."""
        _require_nonempty_string("dataset_name", self.dataset_name)
        _require_nonempty_string("source_url", self.source_url)
        _require_nonempty_string("license", self.license)
        _require_nonempty_string("verified_by", self.verified_by)
        _require_nonempty_string("verified_date", self.verified_date)

        try:
            date.fromisoformat(self.verified_date)
        except ValueError as error:
            raise ManifestValidationError(
                "verified_date must use ISO format YYYY-MM-DD"
            ) from error

        if not self.raw_files:
            raise ManifestValidationError("raw_files must contain at least one file")
        if len(set(self.raw_files)) != len(self.raw_files):
            raise ManifestValidationError("raw_files must not contain duplicates")
        for raw_file in self.raw_files:
            _validate_relative_file_path(raw_file)

        if set(self.checksums) != set(self.raw_files):
            raise ManifestValidationError(
                "checksums keys must exactly match raw_files"
            )
        for raw_file, digest in self.checksums.items():
            if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
                raise ManifestValidationError(
                    f"Invalid lowercase SHA256 for raw file: {raw_file}"
                )

        if len(self.cube_shape) != 3 or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 1
            for size in self.cube_shape
        ):
            raise ManifestValidationError(
                "cube_shape must contain three positive integers [H, W, B]"
            )
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int):
            raise ManifestValidationError("num_classes must be an integer")
        if self.num_classes < 1:
            raise ManifestValidationError("num_classes must be positive")
        if len(self.class_names) != self.num_classes:
            raise ManifestValidationError(
                "class_names length must equal num_classes"
            )
        for class_name in self.class_names:
            _require_nonempty_string("class_name", class_name)
        if len(set(self.class_names)) != len(self.class_names):
            raise ManifestValidationError("class_names must be unique")

        _validate_wavelengths(self.wavelength_nm, self.band_count)
        if self.fwhm_nm is not None:
            if len(self.fwhm_nm) != self.band_count:
                raise ManifestValidationError(
                    "fwhm_nm length must equal the final band count"
                )
            if any(
                isinstance(width, bool)
                or not isinstance(width, (int, float))
                or not math.isfinite(float(width))
                or float(width) <= 0.0
                for width in self.fwhm_nm
            ):
                raise ManifestValidationError(
                    "fwhm_nm values must be finite and strictly positive"
                )

        try:
            retained = retained_band_indices(
                self.original_band_count,
                self.removed_band_indices_original,
            )
        except (TypeError, ValueError) as error:
            raise ManifestValidationError(str(error)) from error
        if len(retained) != self.band_count:
            raise ManifestValidationError(
                "Removed-band mapping does not match the final band count"
            )

        if self.value_type not in _ALLOWED_VALUE_TYPES:
            raise ManifestValidationError(
                f"value_type must be one of {sorted(_ALLOWED_VALUE_TYPES)}"
            )
        if self.wavelength_trust_level == "D":
            raise ManifestValidationError(
                "Wavelength trust level D (linear interpolation) is forbidden"
            )
        if self.wavelength_trust_level not in _ALLOWED_TRUST_LEVELS:
            raise ManifestValidationError(
                f"wavelength_trust_level must be one of {sorted(_ALLOWED_TRUST_LEVELS)}"
            )
        if any(
            not isinstance(split, str) or not split.strip()
            for split in self.standard_splits
        ):
            raise ManifestValidationError(
                "standard_splits entries must be non-empty strings"
            )
        if len(set(self.standard_splits)) != len(self.standard_splits):
            raise ManifestValidationError("standard_splits must be unique")

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical JSON-compatible manifest mapping."""
        return {
            "dataset_name": self.dataset_name,
            "source_url": self.source_url,
            "raw_files": list(self.raw_files),
            "checksums": dict(sorted(self.checksums.items())),
            "cube_shape": list(self.cube_shape),
            "num_classes": self.num_classes,
            "class_names": list(self.class_names),
            "wavelength_nm": list(self.wavelength_nm),
            "fwhm_nm": None if self.fwhm_nm is None else list(self.fwhm_nm),
            "removed_band_indices_original": list(
                self.removed_band_indices_original
            ),
            "value_type": self.value_type,
            "wavelength_trust_level": self.wavelength_trust_level,
            "standard_splits": list(self.standard_splits),
            "license": self.license,
            "verified_by": self.verified_by,
            "verified_date": self.verified_date,
        }


def load_manifest(path: str | Path) -> DatasetManifest:
    """Load and validate a UTF-8 JSON dataset manifest."""
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ManifestValidationError(
            f"Manifest is not valid JSON: {manifest_path}"
        ) from error
    return DatasetManifest.from_dict(payload)


def save_manifest(manifest: DatasetManifest, path: str | Path) -> Path:
    """Validate and atomically save a canonical dataset manifest."""
    manifest.validate()
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def verify_raw_file_checksums(
    manifest: DatasetManifest,
    raw_root: str | Path,
) -> dict[str, str]:
    """Verify every declared raw file against its manifest SHA256."""
    manifest.validate()
    root = Path(raw_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw data root not found: {root}")
    observed: dict[str, str] = {}
    for relative_path in manifest.raw_files:
        raw_path = root / Path(relative_path)
        if not raw_path.is_file():
            raise FileNotFoundError(f"Raw file not found: {raw_path}")
        digest = sha256_file(raw_path)
        expected = manifest.checksums[relative_path]
        if digest != expected:
            raise ManifestValidationError(
                f"SHA256 mismatch for {relative_path}: expected {expected}, got {digest}"
            )
        observed[relative_path] = digest
    return observed


def _require_nonempty_string(field: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{field} must be a non-empty string")


def _validate_relative_file_path(value: object) -> None:
    _require_nonempty_string("raw_file", value)
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ManifestValidationError(
            f"raw_files entries must be safe relative paths: {value}"
        )


def _validate_wavelengths(wavelengths: tuple[float, ...], band_count: int) -> None:
    if len(wavelengths) != band_count:
        raise ManifestValidationError(
            "wavelength_nm length must equal the final band count"
        )
    if any(
        isinstance(wavelength, bool)
        or not isinstance(wavelength, (int, float))
        or not math.isfinite(float(wavelength))
        for wavelength in wavelengths
    ):
        raise ManifestValidationError("wavelength_nm values must be finite numbers")
    if any(
        float(left) >= float(right)
        for left, right in zip(wavelengths, wavelengths[1:])
    ):
        raise ManifestValidationError("wavelength_nm must be strictly increasing")
