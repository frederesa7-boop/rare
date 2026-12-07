#!/usr/bin/env python3
"""Deterministically generate FILE_INVENTORY.csv and SHA256SUMS.txt at repository root."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_GENERATED = {"FILE_INVENTORY.csv", "SHA256SUMS.txt"}
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def classify(rel_posix: str) -> str:
    top = rel_posix.split("/", 1)[0]
    mapping = {
        "replication_archives": "replication_archive",
        "src": "source_code",
        "experiments": "experiment_code",
        "scripts": "cli_script",
        "configs": "configuration",
        "tests": "test_suite",
        "docs": "documentation",
        "paper": "manuscript_asset",
        "third_party": "third_party_provenance",
    }
    return mapping.get(top, "root_metadata")


def main() -> None:
    entries = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in SELF_GENERATED:
            continue
        entries.append((rel, classify(rel), path.stat().st_size, sha256_file(path)))

    inv_path = REPO_ROOT / "FILE_INVENTORY.csv"
    with inv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "category", "bytes", "sha256"])
        writer.writerows(entries)

    sums_path = REPO_ROOT / "SHA256SUMS.txt"
    sums_lines = [f"{sha}  {rel}" for rel, _, _, sha in entries]
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} entries to FILE_INVENTORY.csv and SHA256SUMS.txt")


if __name__ == "__main__":
    main()
