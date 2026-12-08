#!/usr/bin/env python3
"""Build 1/3/5-pixel Toulouse boundary flags aligned to labeled centers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from physem.datasets import (
    build_labeled_center_boundary_flags,
    load_labeled_center_boundary_flags,
    load_toulouse,
    load_toulouse_labeled_index,
    save_labeled_center_boundary_flags,
)
from physem.utils.hashing import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "toulouse" / "labeled_boundary_flags.npz"
)
REPORT_PATH = PROJECT_ROOT / "outputs" / "logs" / "toulouse_boundary_index.json"


def main() -> None:
    """Create and verify compact flags from original rasterized Toulouse GT."""
    scene = load_toulouse(
        PROJECT_ROOT / "data" / "raw" / "toulouse" / "TlseHypDataSet"
    )
    index = load_toulouse_labeled_index(
        PROJECT_ROOT / "data" / "processed" / "toulouse" / "labeled_index.npz"
    )
    flags = build_labeled_center_boundary_flags(
        index.tile_indices,
        index.rows,
        index.columns,
        index.class_ids,
        tuple((tile.header.lines, tile.header.samples) for tile in scene.tiles),
        labeled_index_sha256=index.index_sha256,
        widths=(1, 3, 5),
        connectivity=4,
        include_background_boundaries=True,
    )
    save_labeled_center_boundary_flags(flags, OUTPUT_PATH)
    verified = load_labeled_center_boundary_flags(
        OUTPUT_PATH, expected_labeled_index_sha256=index.index_sha256
    )
    report = {
        "status": "passed",
        "dataset": "toulouse",
        "labeled_centers": len(index),
        "widths": list(verified.widths),
        "connectivity": verified.connectivity,
        "include_background_boundaries": verified.include_background_boundaries,
        "boundary_counts": {
            str(width): int(verified.for_width(width).sum())
            for width in verified.widths
        },
        "boundary_fraction": {
            str(width): float(verified.for_width(width).mean())
            for width in verified.widths
        },
        "boundary_counts_by_class": {
            str(width): {
                str(class_id): int(
                    verified.for_width(width)[index.class_ids == class_id].sum()
                )
                for class_id in range(1, scene.num_classes + 1)
            }
            for width in verified.widths
        },
        "boundary_sha256": verified.boundary_sha256,
        "file": str(OUTPUT_PATH.relative_to(PROJECT_ROOT)),
        "file_sha256": sha256_file(OUTPUT_PATH),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
