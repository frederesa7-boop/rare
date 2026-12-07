#!/usr/bin/env python3
"""Fetch a pinned external project without adding it to this repository."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def _run(command: list[str], cwd: Path | None = None) -> None:
    completed = subprocess.run(command, cwd=cwd, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"command failed with exit code {completed.returncode}: {command[0]}")


def main() -> None:
    root = Path(__file__).resolve().parent
    lock = json.loads((root / "versions.lock.json").read_text("utf-8"))
    projects = {row["id"]: row for row in lock["projects"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=sorted(projects), required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--acknowledge-licence-review", action="store_true")
    args = parser.parse_args()

    project = projects[args.project]
    if project["licence_class"] == "unknown" and not args.acknowledge_licence_review:
        raise SystemExit(
            "this source has unknown redistribution terms; rerun with "
            "--acknowledge-licence-review only after reviewing the upstream terms"
        )
    destination_root = args.destination.resolve()
    target = destination_root / project["id"]
    if target.exists():
        raise SystemExit(f"refusing to overwrite existing path: {target}")
    destination_root.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--filter=blob:none", "--no-checkout", project["source_url"], str(target)])
    _run(["git", "checkout", "--detach", project["commit"]], cwd=target)
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=target, check=True, capture_output=True, text=True
    )
    observed = completed.stdout.strip()
    if observed != project["commit"]:
        raise SystemExit(f"pinned commit mismatch: expected {project['commit']}, got {observed}")
    print(f"fetched {project['name']} at {observed} into {target}")


if __name__ == "__main__":
    main()
