#!/usr/bin/env python3
"""Regenerate SHA-256 entries for the compact TRIAGE evidence manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts" / "expected_results" / "triage" / "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for item in payload["files"]:
        path = ROOT / item["path"]
        if not path.is_file():
            raise SystemExit(f"missing artifact: {item['path']}")
        item["sha256"] = sha256(path)
        item["bytes"] = path.stat().st_size
    MANIFEST.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
