#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_EXCLUDED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".test-work",
    "__pycache__",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_excluding(excluded: set[Path]) -> list[Path]:
    normalized = {path.resolve(strict=False) for path in excluded}
    files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and not (set(path.relative_to(ROOT).parts) & RUNTIME_EXCLUDED_DIRS)
        and path.resolve(strict=False) not in normalized
    ]
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def write_inventory(path: Path, excluded: set[Path]) -> int:
    rows = []
    for source in files_excluding(excluded):
        rows.append(
            {
                "path": source.relative_to(ROOT).as_posix(),
                "bytes": source.stat().st_size,
                "sha256": sha256(source),
            }
        )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=("path", "bytes", "sha256"), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    return len(rows)


def write_checksums(
    path: Path,
    excluded: set[Path],
    included: set[Path] | None = None,
) -> int:
    sources = set(files_excluding(excluded))
    sources.update(
        source
        for source in (included or set())
        if source.is_file() and source.resolve(strict=False) not in {
            item.resolve(strict=False) for item in excluded
        }
    )
    lines = [
        f"{sha256(source)}  {source.relative_to(ROOT).as_posix()}"
        for source in sorted(sources, key=lambda item: item.relative_to(ROOT).as_posix())
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    return len(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic PACE file and SHA-256 inventories")
    parser.add_argument("--inventory", type=Path, default=ROOT / "FILE_INVENTORY.csv")
    parser.add_argument("--checksums", type=Path, default=ROOT / "SHA256SUMS.txt")
    args = parser.parse_args()
    inventory = args.inventory.resolve(strict=False)
    checksums = args.checksums.resolve(strict=False)
    count = write_inventory(inventory, {inventory, checksums})
    checksum_count = write_checksums(checksums, {checksums}, {inventory})
    payload = {
        "inventory": inventory.relative_to(ROOT).as_posix(),
        "inventory_rows": count,
        "checksums": checksums.relative_to(ROOT).as_posix(),
        "checksum_rows": checksum_count,
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
