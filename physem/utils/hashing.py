"""Stable hashes and local Git provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def stable_hash(value: Any) -> str:
    """Hash JSON-compatible data using a canonical serialization."""
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute SHA256 without loading the full file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(project_root: str | Path) -> dict[str, str | bool | None]:
    """Return commit and dirty state without failing outside a Git checkout."""
    root = Path(project_root).resolve()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def manifest_hash(path: str | Path | None) -> str | None:
    """Return a manifest hash, or None when Stage 0 has no manifest yet."""
    if path is None:
        return None
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Configured manifest does not exist: {manifest_path}")
    return sha256_file(manifest_path)
