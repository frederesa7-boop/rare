"""Artifact and lineage manifest validation."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from .config import EXPECTED_EXPERIMENT_IDS, EXPECTED_FAMILIES


SHA256 = re.compile(r"^[0-9a-f]{64}$")
LICENCE_CLASSES = {"public", "restricted", "unknown"}


class ManifestError(ValueError):
    """Raised when a reproducibility manifest violates the locked schema."""


def _hash_or_none(value: Any, field: str) -> None:
    if value is not None and not (isinstance(value, str) and SHA256.fullmatch(value)):
        raise ManifestError(f"{field} must be a lowercase sha256 or null")


def _portable(path: str) -> bool:
    return not re.match(r"^[A-Za-z]:[\\/]", path) and not path.startswith(("/", "\\"))


def validate_lineage_manifest(data: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    rows = data.get("experiments")
    if not isinstance(rows, list):
        raise ManifestError("experiments must be a list")
    ids = [row.get("experiment_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ManifestError("duplicate experiment_id")
    if set(ids) != EXPECTED_EXPERIMENT_IDS or set(ids) != set(config["experiments"]):
        raise ManifestError("lineage experiment coverage drift")
    for row in rows:
        if row.get("licence_class") not in LICENCE_CLASSES:
            raise ManifestError(f"invalid licence class for {row['experiment_id']}")
        if row.get("replay_units") not in {567, 2012}:
            raise ManifestError(f"invalid replay-unit count for {row['experiment_id']}")
        if not set(row.get("families", [])).issubset(EXPECTED_FAMILIES):
            raise ManifestError(f"unknown family for {row['experiment_id']}")
        if row.get("alpha_points") != 24 or row.get("lambda_points") != 41:
            raise ManifestError(f"grid coverage drift for {row['experiment_id']}")
        _hash_or_none(row.get("input_sha256"), "input_sha256")
        outputs = row.get("outputs", [])
        if not outputs:
            raise ManifestError(f"missing outputs for {row['experiment_id']}")
        for output in outputs:
            if not _portable(output["path"]):
                raise ManifestError("output path must be repository-relative")
            _hash_or_none(output.get("sha256"), "output sha256")
    return data


def validate_release_manifest(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("publication_state") not in {"local-release-candidate", "published"}:
        raise ManifestError("invalid publication state")
    rows = data.get("assets")
    if not isinstance(rows, list) or not rows:
        raise ManifestError("release assets must be a non-empty list")
    tiers = [row.get("tier") for row in rows]
    if len(tiers) != len(set(tiers)):
        raise ManifestError("duplicate release tier")
    for row in rows:
        path = row.get("archive_path", "")
        if not _portable(path) or ".." not in PurePosixPath(path).parts:
            raise ManifestError("archive path must be a portable sibling-relative path")
        if row.get("licence_class") not in LICENCE_CLASSES:
            raise ManifestError("invalid licence class")
        _hash_or_none(row.get("sha256"), "sha256")
        if row.get("status") == "built" and row.get("sha256") is None:
            raise ManifestError("built asset requires sha256")
        for field in ("file_count", "uncompressed_bytes", "archive_bytes"):
            value = row.get(field)
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ManifestError(f"invalid {field}")
    return data
