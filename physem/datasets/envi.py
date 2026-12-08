"""Strict, dependency-light ENVI header and raster ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Mapping

import numpy as np
from numpy.typing import NDArray


_ENVI_DTYPES: Mapping[int, np.dtype] = {
    1: np.dtype("u1"),
    2: np.dtype("i2"),
    3: np.dtype("i4"),
    4: np.dtype("f4"),
    5: np.dtype("f8"),
    6: np.dtype("c8"),
    9: np.dtype("c16"),
    12: np.dtype("u2"),
    13: np.dtype("u4"),
    14: np.dtype("i8"),
    15: np.dtype("u8"),
}
_NUMBER_SPLIT = re.compile(r"[\s,]+")


class EnviFormatError(ValueError):
    """Raised when an ENVI header or binary violates a required invariant."""


@dataclass(frozen=True)
class EnviHeader:
    """Validated ENVI raster metadata."""

    path: Path
    samples: int
    lines: int
    bands: int
    header_offset: int
    data_type: int
    interleave: str
    byte_order: int
    fields: dict[str, str]

    @property
    def shape_hwb(self) -> tuple[int, int, int]:
        """Return the logical raster shape in height-width-band order."""
        return (self.lines, self.samples, self.bands)

    @property
    def dtype(self) -> np.dtype:
        """Return a NumPy dtype with the header's explicit byte order."""
        base = _ENVI_DTYPES[self.data_type]
        if base.itemsize == 1:
            return base
        return base.newbyteorder("<" if self.byte_order == 0 else ">")

    def numeric_list(self, field: str) -> tuple[float, ...] | None:
        """Parse an optional comma/whitespace-separated numeric list."""
        raw = self.fields.get(field.lower())
        if raw is None:
            return None
        value = raw.strip()
        if not (value.startswith("{") and value.endswith("}")):
            raise EnviFormatError(f"ENVI field '{field}' must use braces")
        tokens = [token for token in _NUMBER_SPLIT.split(value[1:-1].strip()) if token]
        try:
            parsed = tuple(float(token) for token in tokens)
        except ValueError as error:
            raise EnviFormatError(f"ENVI field '{field}' contains non-numeric data") from error
        if not parsed or not np.isfinite(np.asarray(parsed)).all():
            raise EnviFormatError(f"ENVI field '{field}' must contain finite numbers")
        return parsed


@dataclass(frozen=True)
class EnviImage:
    """An ENVI header paired with an `[H, W, B]` memory-mapped array view."""

    data: NDArray[np.generic]
    header: EnviHeader


def read_envi_header(path: str | Path) -> EnviHeader:
    """Read and strictly validate the core fields of an ENVI header."""
    header_path = Path(path).resolve()
    if not header_path.is_file():
        raise FileNotFoundError(f"ENVI header not found: {header_path}")
    text = header_path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if not lines or lines[0].strip().upper() != "ENVI":
        raise EnviFormatError(f"Missing ENVI signature: {header_path}")

    fields: dict[str, str] = {}
    index = 1
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith(";"):
            continue
        if "=" not in line:
            raise EnviFormatError(f"Malformed ENVI header line: {line!r}")
        key, value = line.split("=", 1)
        normalized_key = " ".join(key.lower().split())
        if not normalized_key:
            raise EnviFormatError("ENVI header contains an empty field name")
        if normalized_key in fields:
            raise EnviFormatError(f"Duplicate ENVI field: {normalized_key}")
        chunks = [value.strip()]
        brace_depth = value.count("{") - value.count("}")
        while brace_depth > 0 and index < len(lines):
            continuation = lines[index].strip()
            index += 1
            chunks.append(continuation)
            brace_depth += continuation.count("{") - continuation.count("}")
        if brace_depth != 0:
            raise EnviFormatError(f"Unbalanced braces in ENVI field: {normalized_key}")
        fields[normalized_key] = " ".join(chunks)

    def required_integer(name: str, *, minimum: int) -> int:
        if name not in fields:
            raise EnviFormatError(f"Missing required ENVI field: {name}")
        try:
            parsed = int(fields[name])
        except ValueError as error:
            raise EnviFormatError(f"ENVI field '{name}' must be an integer") from error
        if parsed < minimum:
            raise EnviFormatError(f"ENVI field '{name}' must be >= {minimum}")
        return parsed

    samples = required_integer("samples", minimum=1)
    raster_lines = required_integer("lines", minimum=1)
    bands = required_integer("bands", minimum=1)
    header_offset = required_integer("header offset", minimum=0)
    data_type = required_integer("data type", minimum=1)
    if data_type not in _ENVI_DTYPES:
        raise EnviFormatError(f"Unsupported ENVI data type: {data_type}")
    interleave = fields.get("interleave", "").strip().lower()
    if interleave not in {"bsq", "bil", "bip"}:
        raise EnviFormatError(f"Unsupported ENVI interleave: {interleave!r}")
    byte_order = required_integer("byte order", minimum=0)
    if byte_order not in {0, 1}:
        raise EnviFormatError("ENVI byte order must be 0 (little) or 1 (big)")
    return EnviHeader(
        path=header_path,
        samples=samples,
        lines=raster_lines,
        bands=bands,
        header_offset=header_offset,
        data_type=data_type,
        interleave=interleave,
        byte_order=byte_order,
        fields=fields,
    )


def open_envi(
    data_path: str | Path,
    header_path: str | Path,
    *,
    expected_shape_hwb: tuple[int, int, int] | None = None,
) -> EnviImage:
    """Open an ENVI raster as an `[H, W, B]` memmap view after size checks."""
    binary_path = Path(data_path).resolve()
    if not binary_path.is_file():
        raise FileNotFoundError(f"ENVI binary not found: {binary_path}")
    header = read_envi_header(header_path)
    if expected_shape_hwb is not None and header.shape_hwb != expected_shape_hwb:
        raise EnviFormatError(
            f"ENVI shape mismatch: expected {expected_shape_hwb}, "
            f"header declares {header.shape_hwb}"
        )
    element_count = header.lines * header.samples * header.bands
    expected_bytes = header.header_offset + element_count * header.dtype.itemsize
    actual_bytes = binary_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise EnviFormatError(
            f"ENVI binary size mismatch for {binary_path}: "
            f"expected {expected_bytes} bytes, found {actual_bytes}"
        )
    flat = np.memmap(
        binary_path,
        dtype=header.dtype,
        mode="r",
        offset=header.header_offset,
        shape=(element_count,),
    )
    if header.interleave == "bsq":
        data = flat.reshape(header.bands, header.lines, header.samples).transpose(1, 2, 0)
    elif header.interleave == "bil":
        data = flat.reshape(header.lines, header.bands, header.samples).transpose(0, 2, 1)
    else:
        data = flat.reshape(header.lines, header.samples, header.bands)
    return EnviImage(data=data, header=header)
