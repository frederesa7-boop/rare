#!/usr/bin/env python3
"""Verify or replay the dependency-ordered main plus supplement suites."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return subprocess.call([sys.executable, str(ROOT / "scripts" / "run_experiments.py"), "--suite", "all", *args], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
