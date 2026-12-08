"""Strict loaders for the Salinas and WHU-Hi-HongHu scenes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat

from physem.datasets.envi import EnviFormatError, open_envi


SALINAS_CLASS_NAMES = (
    "Broccoli_green_weeds_1",
    "Broccoli_green_weeds_2",
    "Fallow",
    "Fallow_rough_plow",
    "Fallow_smooth",
    "Stubble",
    "Celery",
    "Grapes_untrained",
    "Soil_vinyard_develop",
    "Corn_senesced_green_weeds",
    "Lettuce_romaine_4wk",
    "Lettuce_romaine_5wk",
    "Lettuce_romaine_6wk",
    "Lettuce_romaine_7wk",
    "Vinyard_untrained",
    "Vinyard_vertical_trellis",
)

HONGHU_CLASS_NAMES = (
    "Red roof",
    "Road",
    "Bare soil",
    "Cotton",
    "Cotton firewood",
    "Rape",
    "Chinese cabbage",
    "Pakchoi",
    "Cabbage",
    "Tuber mustard",
    "Brassica parachinensis",
    "Brassica chinensis",
    "Small Brassica chinensis",
    "Lactuca sativa",
    "Celtuce",
    "Film covered lettuce",
    "Romaine lettuce",
    "Carrot",
    "White radish",
    "Garlic sprout",
    "Broad bean",
    "Tree",
)

INDIAN_PINES_CLASS_NAMES = (
    "Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture",
    "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed", "Oats",
    "Soybean-notill", "Soybean-mintill", "Soybean-clean", "Wheat", "Woods",
    "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers",
)

PAVIA_UNIVERSITY_CLASS_NAMES = (
    "Asphalt", "Meadows", "Gravel", "Trees", "Painted-metal-sheets",
    "Bare-Soil", "Bitumen", "Self-Blocking-Bricks", "Shadows",
)


@dataclass(frozen=True)
class HyperspectralScene:
    """One validated hyperspectral cube, label map, and spectral metadata."""

    name: str
    cube: NDArray[np.generic]
    labels: NDArray[np.integer]
    class_names: tuple[str, ...]
    wavelength_nm: tuple[float, ...] | None
    fwhm_nm: tuple[float, ...] | None
    wavelength_trust_level: Literal["A", "B"] | None
    physical_experiments_enabled: bool
    source_paths: tuple[Path, ...]

    @property
    def num_classes(self) -> int:
        """Return the number of foreground label classes."""
        return len(self.class_names)

    @property
    def shape_hwb(self) -> tuple[int, int, int]:
        """Return the cube shape as a concrete integer tuple."""
        return tuple(int(value) for value in self.cube.shape)  # type: ignore[return-value]


def load_salinas(root: str | Path, *, validate_finite: bool = True) -> HyperspectralScene:
    """Load corrected Salinas data without fabricating missing wavelengths."""
    scene_root = Path(root).resolve()
    cube_path = scene_root / "Salinas_corrected.mat"
    label_path = scene_root / "Salinas_gt.mat"
    for path in (cube_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Salinas file not found: {path}")
    cube_payload = loadmat(cube_path, variable_names=["salinas_corrected"])
    label_payload = loadmat(label_path, variable_names=["salinas_gt"])
    if "salinas_corrected" not in cube_payload:
        raise KeyError(f"MAT variable 'salinas_corrected' missing from {cube_path}")
    if "salinas_gt" not in label_payload:
        raise KeyError(f"MAT variable 'salinas_gt' missing from {label_path}")
    cube = np.asarray(cube_payload["salinas_corrected"])
    labels = np.asarray(label_payload["salinas_gt"])
    _validate_scene_arrays(
        cube,
        labels,
        expected_shape=(512, 217, 204),
        num_classes=16,
        validate_finite=validate_finite,
    )
    return HyperspectralScene(
        name="salinas",
        cube=cube,
        labels=labels,
        class_names=SALINAS_CLASS_NAMES,
        wavelength_nm=None,
        fwhm_nm=None,
        wavelength_trust_level=None,
        physical_experiments_enabled=False,
        source_paths=(cube_path, label_path),
    )


def load_honghu(root: str | Path, *, validate_finite: bool = True) -> HyperspectralScene:
    """Open HongHu through its original ENVI headers and real wavelengths."""
    scene_root = Path(root).resolve()
    cube_path = scene_root / "WHU-Hi-HongHu.bsq"
    cube_header_path = scene_root / "WHU-Hi-HongHu.hdr"
    label_path = scene_root / "WHU-Hi-HongHu_gt.bsq"
    label_header_path = scene_root / "WHU-Hi-HongHu_gt.hdr"
    cube_image = open_envi(
        cube_path,
        cube_header_path,
        expected_shape_hwb=(940, 475, 270),
    )
    label_image = open_envi(
        label_path,
        label_header_path,
        expected_shape_hwb=(940, 475, 1),
    )
    cube = cube_image.data
    labels = label_image.data[:, :, 0]
    wavelengths = cube_image.header.numeric_list("wavelength")
    if wavelengths is None:
        raise EnviFormatError("HongHu header is missing required real wavelengths")
    if len(wavelengths) != cube.shape[-1]:
        raise EnviFormatError(
            "HongHu wavelength count does not equal the ENVI band count"
        )
    wavelength_array = np.asarray(wavelengths, dtype=np.float64)
    if not np.all(np.diff(wavelength_array) > 0.0):
        raise EnviFormatError("HongHu wavelengths must be strictly increasing")
    units = cube_image.header.fields.get("wavelength units", "").strip().lower()
    if units not in {"nanometer", "nanometers", "nm"}:
        raise EnviFormatError(
            f"HongHu wavelength units must be nanometers, received {units!r}"
        )
    fwhm = cube_image.header.numeric_list("fwhm")
    if fwhm is not None and len(fwhm) != cube.shape[-1]:
        raise EnviFormatError("HongHu FWHM count does not equal the band count")
    _validate_scene_arrays(
        cube,
        labels,
        expected_shape=(940, 475, 270),
        num_classes=22,
        validate_finite=validate_finite,
    )
    return HyperspectralScene(
        name="whu_hi_honghu",
        cube=cube,
        labels=labels,
        class_names=HONGHU_CLASS_NAMES,
        wavelength_nm=wavelengths,
        fwhm_nm=fwhm,
        wavelength_trust_level="A",
        physical_experiments_enabled=True,
        source_paths=(cube_path, cube_header_path, label_path, label_header_path),
    )


def load_indian_pines(
    root: str | Path, *, validate_finite: bool = True
) -> HyperspectralScene:
    """Load the standard 200-band corrected Indian Pines benchmark."""
    return _load_mat_scene(
        root,
        name="indian_pines",
        cube_filename="Indian_pines_corrected.mat",
        cube_key="indian_pines_corrected",
        label_filename="Indian_pines_gt.mat",
        label_key="indian_pines_gt",
        expected_shape=(145, 145, 200),
        class_names=INDIAN_PINES_CLASS_NAMES,
        validate_finite=validate_finite,
    )


def load_pavia_university(
    root: str | Path, *, validate_finite: bool = True
) -> HyperspectralScene:
    """Load the standard 103-band Pavia University benchmark."""
    return _load_mat_scene(
        root,
        name="pavia_university",
        cube_filename="PaviaU.mat",
        cube_key="paviaU",
        label_filename="PaviaU_gt.mat",
        label_key="paviaU_gt",
        expected_shape=(610, 340, 103),
        class_names=PAVIA_UNIVERSITY_CLASS_NAMES,
        validate_finite=validate_finite,
    )


def _validate_scene_arrays(
    cube: NDArray[np.generic],
    labels: NDArray[np.generic],
    *,
    expected_shape: tuple[int, int, int],
    num_classes: int,
    validate_finite: bool,
) -> None:
    """Validate shared cube and foreground-label invariants."""
    if cube.shape != expected_shape:
        raise ValueError(f"Cube shape must be {expected_shape}, received {cube.shape}")
    if labels.shape != expected_shape[:2]:
        raise ValueError(
            f"Label shape must be {expected_shape[:2]}, received {labels.shape}"
        )
    if not np.issubdtype(cube.dtype, np.number) or np.iscomplexobj(cube):
        raise TypeError(f"Cube must contain real numeric values, received {cube.dtype}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"Labels must use an integer dtype, received {labels.dtype}")
    label_ids = np.unique(labels)
    expected_ids = np.arange(num_classes + 1)
    if not np.array_equal(label_ids, expected_ids):
        raise ValueError(
            f"Labels must contain every ID 0..{num_classes}, received {label_ids.tolist()}"
        )
    if validate_finite:
        for start in range(0, cube.shape[0], 32):
            chunk = cube[start : start + 32]
            if not np.isfinite(chunk).all():
                raise ValueError(f"Cube contains NaN/Inf in rows {start}:{start + 32}")


def _load_mat_scene(
    root: str | Path,
    *,
    name: str,
    cube_filename: str,
    cube_key: str,
    label_filename: str,
    label_key: str,
    expected_shape: tuple[int, int, int],
    class_names: tuple[str, ...],
    validate_finite: bool,
) -> HyperspectralScene:
    scene_root = Path(root).resolve()
    cube_path = scene_root / cube_filename
    label_path = scene_root / label_filename
    for path in (cube_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required {name} file not found: {path}")
    cube_payload = loadmat(cube_path, variable_names=[cube_key])
    label_payload = loadmat(label_path, variable_names=[label_key])
    if cube_key not in cube_payload:
        raise KeyError(f"MAT variable {cube_key!r} missing from {cube_path}")
    if label_key not in label_payload:
        raise KeyError(f"MAT variable {label_key!r} missing from {label_path}")
    cube = np.asarray(cube_payload[cube_key])
    labels = np.asarray(label_payload[label_key])
    _validate_scene_arrays(
        cube,
        labels,
        expected_shape=expected_shape,
        num_classes=len(class_names),
        validate_finite=validate_finite,
    )
    return HyperspectralScene(
        name=name,
        cube=cube,
        labels=labels,
        class_names=class_names,
        wavelength_nm=None,
        fwhm_nm=None,
        wavelength_trust_level=None,
        physical_experiments_enabled=False,
        source_paths=(cube_path, label_path),
    )
