#!/usr/bin/env python3
"""Verify repository checksums, file inventory, experiment registry, and release hygiene.

Usage:
    python -B -X utf8 scripts/verify_repository.py
    python -B -X utf8 scripts/verify_repository.py --json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_GENERATED = {"FILE_INVENTORY.csv", "SHA256SUMS.txt"}
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".npz"}

EXPECTED_ARCHIVES = {
    "replication_archives/RARE_IST_R1_30ep_Primary_20261206.zip": "ca64a2107b1b1d643d18b4e72d45acabe992cf8610d91d379f850eaf34373e8f",
    "replication_archives/RARE_R1_outcome_data.zip": "578bc5c2cff994ce3320f269dbfa88149273b1fe3f4a9de4fc604aaa69fd8a2c",
    "replication_archives/RARE_IST_R1_Replication_Package_20261204.zip": "e89a5d7c28f65229d063289d28017b674f13be70d74260c9d5ae956f909cea84",
    "replication_archives/RARE_IST_R1_Addendum_20261205.zip": "79ef028f11b187c3d2c444b4fc99b76996cb422f40766c84945e5610b9da9d6f",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify() -> dict:
    errors: list[str] = []

    # 1. Enumerate actual files
    actual: dict[str, tuple[int, str]] = {}
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in SELF_GENERATED:
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"Forbidden binary artifact present: {rel}")
        if "d3r" in path.name.lower() and rel != "src/baselines/d3r.py":
            errors.append(f"Unexpected D3R file present: {rel}")
        actual[rel] = (path.stat().st_size, sha256_file(path))

    # 2. Verify SHA256SUMS.txt
    sums_path = REPO_ROOT / "SHA256SUMS.txt"
    if not sums_path.is_file():
        errors.append("Missing SHA256SUMS.txt")
    else:
        recorded_sums: dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            sha, rel = line.split("  ", 1)
            recorded_sums[rel] = sha
        for rel, (_, sha) in actual.items():
            if recorded_sums.get(rel) != sha:
                errors.append(f"SHA256SUMS mismatch or missing: {rel}")
        extra = set(recorded_sums) - set(actual)
        for rel in sorted(extra):
            errors.append(f"SHA256SUMS lists missing file: {rel}")

    # 3. Verify FILE_INVENTORY.csv
    inv_path = REPO_ROOT / "FILE_INVENTORY.csv"
    if not inv_path.is_file():
        errors.append("Missing FILE_INVENTORY.csv")
    else:
        recorded_inv: dict[str, tuple[int, str]] = {}
        with inv_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                recorded_inv[row["path"]] = (int(row["bytes"]), row["sha256"])
        if recorded_inv != actual:
            errors.append("FILE_INVENTORY.csv out of sync with repository files")

    # 4. Verify 4 published archive digests
    for rel, expected_sha in EXPECTED_ARCHIVES.items():
        if rel not in actual or actual[rel][1] != expected_sha:
            errors.append(f"Published archive digest mismatch: {rel}")

    # 5. Verify configs/experiments.json script paths
    reg = json.loads((REPO_ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    for exp in reg["experiments"]:
        if exp["script"] not in actual:
            errors.append(f"Experiment script missing: {exp['script']}")
        for arch in exp["archives"]:
            if f"replication_archives/{arch}" not in actual:
                errors.append(f"Experiment archive missing: {arch}")

    return {
        "status": "PASS" if not errors else "FAIL",
        "tracked_files": len(actual),
        "registered_experiments": len(reg["experiments"]),
        "main_experiments": len(reg["suites"]["main"]),
        "supplement_experiments": len(reg["suites"]["supplement"]),
        "published_archives_verified": len(EXPECTED_ARCHIVES),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = verify()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[{report['status']}] verified {report['tracked_files']} files, "
            f"{report['registered_experiments']} experiments "
            f"({report['main_experiments']} main + {report['supplement_experiments']} supplement), "
            f"{report['published_archives_verified']} archives"
        )
        for err in report["errors"]:
            print(f"  ERROR: {err}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
