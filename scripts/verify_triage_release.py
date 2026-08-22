#!/usr/bin/env python3
"""Verify lightweight TRIAGE evidence without requiring private replay inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "triage_experiments.json"
TRIAGE_ROOT = ROOT / "artifacts" / "expected_results" / "triage"
TRIAGE_MANIFEST = TRIAGE_ROOT / "manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def verify(experiment: str | None = None) -> dict:
    registry = load_registry()
    rows = registry["experiments"]
    selected = [row for row in rows if experiment is None or row["id"] == experiment]
    if experiment is not None and not selected:
        raise ValueError(f"unknown TRIAGE experiment: {experiment}")
    failures: list[str] = []
    checked: list[dict] = []
    for row in selected:
        path = ROOT / row["artifact"]
        record = {"id": row["id"], "artifact": row["artifact"], "exists": path.is_file()}
        if not path.is_file():
            failures.append(f"{row['id']}: missing {row['artifact']}")
        else:
            record["sha256"] = _sha256(path)
        checked.append(record)
    if experiment is None and TRIAGE_MANIFEST.is_file():
        manifest = json.loads(TRIAGE_MANIFEST.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            path = ROOT / item["path"]
            if path.is_file() and item.get("sha256") and _sha256(path) != item["sha256"]:
                failures.append(f"manifest hash mismatch: {item['path']}")
    headline = TRIAGE_ROOT / "headline_metrics.json"
    if not headline.is_file():
        failures.append("headline_metrics: missing artifacts/expected_results/triage/headline_metrics.json")
    return {"status": "pass" if not failures else "fail", "failures": failures, "checked": checked}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        payload = verify(args.experiment)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
