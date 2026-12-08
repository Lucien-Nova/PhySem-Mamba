"""Configuration loading and validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import yaml


Config = dict[str, Any]
ConfigSchema = Literal["stage0", "model_smoke"]


def load_config(path: str | Path, *, schema: ConfigSchema = "stage0") -> Config:
    """Load a YAML mapping and fail loudly for missing or malformed configs."""
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise TypeError(f"Configuration root must be a mapping: {config_path}")
    if schema == "stage0":
        validate_stage0_config(loaded)
    elif schema == "model_smoke":
        validate_model_smoke_config(loaded)
    else:
        raise ValueError(f"Unsupported configuration schema: {schema}")
    return loaded


def validate_stage0_config(config: Config) -> None:
    """Validate the fields required by the Stage 0 runner."""
    required = ("project", "model", "training", "paths")
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"Missing configuration sections: {missing}")
    if int(config["training"]["total_steps"]) < 1:
        raise ValueError("training.total_steps must be at least 1")
    if int(config["training"]["batch_size"]) < 1:
        raise ValueError("training.batch_size must be at least 1")


def validate_model_smoke_config(config: Config) -> None:
    """Validate fields required by the model-interface smoke runner."""
    required = ("project", "metadata", "model", "smoke", "paths")
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"Missing configuration sections: {missing}")
    positive_integer_fields = (
        ("metadata", "expected_bands"),
        ("model", "patch_size"),
        ("model", "d_model"),
        ("model", "max_bands"),
        ("model", "num_classes"),
        ("model", "num_layers"),
        ("smoke", "batch_size"),
    )
    for section, field in positive_integer_fields:
        if int(config[section][field]) < 1:
            raise ValueError(f"{section}.{field} must be positive")
    if int(config["model"]["patch_size"]) % 2 == 0:
        raise ValueError("model.patch_size must be odd")
    ranges = config["smoke"].get("attribute_ranges_nm")
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("smoke.attribute_ranges_nm must be a non-empty list")
    for interval in ranges:
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or float(interval[0]) >= float(interval[1])
        ):
            raise ValueError(
                "Every smoke attribute range must be [minimum, maximum]"
            )


def copy_config(config: Config) -> Config:
    """Return an independent copy suitable for test-time overrides."""
    return deepcopy(config)
