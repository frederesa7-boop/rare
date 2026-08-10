"""Build and verify the immutable SHA-256 context-store manifest."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


MANIFEST_SCHEMA = "pace-context-manifest-v1"
HASH_CHUNK = 1024 * 1024


class ManifestMismatch(RuntimeError):
    """The supplied context store does not match its checked manifest."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_record(entry: dict) -> bytes:
    return (
        f'{entry["relative_path"]}\0{entry["byte_size"]}\0'
        f'{entry["sha256"]}\n'
    ).encode("utf-8")


def aggregate_files(entries: list[dict]) -> str:
    digest = hashlib.sha256()
    for entry in sorted(entries, key=lambda item: item["relative_path"]):
        digest.update(_canonical_record(entry))
    return digest.hexdigest()


def _inspect_context(path: Path) -> tuple[str, str, int]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"y", "a", "b", "T", "fit_rows", "meta_json"}
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"missing arrays {sorted(missing)}")
            meta = json.loads(str(archive["meta_json"]))
            stream_id = str(meta["stream_id"])
            family = str(meta["dataset_family"])
            total = int(archive["T"])
            if np.asarray(archive["y"]).shape[0] != total:
                raise ValueError("y length does not equal T")
    except Exception as exc:
        raise ManifestMismatch(f"invalid context {path.name}: {exc}") from exc
    if stream_id != path.stem:
        raise ManifestMismatch(
            f"invalid context {path.name}: stream_id does not match filename"
        )
    return stream_id, family, total


def build_context_manifest(contexts_dir: Path | str) -> dict:
    root = Path(contexts_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"context directory not found: {root}")
    files = []
    for path in sorted(root.glob("*.npz"), key=lambda item: item.name):
        stream_id, family, total = _inspect_context(path)
        files.append(
            {
                "relative_path": path.name,
                "byte_size": path.stat().st_size,
                "sha256": sha256_file(path),
                "stream_id": stream_id,
                "dataset_family": family,
                "T": total,
            }
        )
    return {
        "schema_version": MANIFEST_SCHEMA,
        "hash_algorithm": "sha256",
        "aggregate_algorithm": "sha256(canonical relative_path\\0byte_size\\0sha256\\n)",
        "file_count": len(files),
        "total_bytes": sum(item["byte_size"] for item in files),
        "aggregate_sha256": aggregate_files(files),
        "files": files,
    }


def verify_context_manifest(contexts_dir: Path | str, manifest: dict) -> dict:
    root = Path(contexts_dir).resolve()
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ManifestMismatch("unsupported context manifest schema")
    expected = {item["relative_path"]: item for item in manifest.get("files", [])}
    actual_names = {path.name for path in root.glob("*.npz")}
    expected_names = set(expected)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise ManifestMismatch(f"context file set mismatch: missing={missing} extra={extra}")
    checked = []
    for name in sorted(expected):
        entry = expected[name]
        path = root / name
        size = path.stat().st_size
        if size != int(entry["byte_size"]):
            raise ManifestMismatch(
                f"{name}: byte size {size} != manifest {entry['byte_size']}"
            )
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise ManifestMismatch(f"{name}: SHA-256 mismatch")
        stream_id, family, total = _inspect_context(path)
        metadata = {
            "stream_id": stream_id,
            "dataset_family": family,
            "T": total,
        }
        expected_metadata = {
            key: entry.get(key) for key in metadata
        }
        if metadata != expected_metadata:
            raise ManifestMismatch(
                f"{name}: metadata mismatch: actual={metadata!r} "
                f"manifest={expected_metadata!r}"
            )
        checked.append(entry)
    file_count = len(checked)
    total_bytes = sum(int(item["byte_size"]) for item in checked)
    aggregate = aggregate_files(checked)
    if file_count != int(manifest.get("file_count", -1)):
        raise ManifestMismatch("manifest file_count mismatch")
    if total_bytes != int(manifest.get("total_bytes", -1)):
        raise ManifestMismatch("manifest total_bytes mismatch")
    if aggregate != manifest.get("aggregate_sha256"):
        raise ManifestMismatch("manifest aggregate SHA-256 mismatch")
    return {
        "file_count": file_count,
        "total_bytes": total_bytes,
        "aggregate_sha256": aggregate,
    }


def load_manifest(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: Path | str, value: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
