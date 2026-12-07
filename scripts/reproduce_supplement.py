#!/usr/bin/env python3
"""Verify and recompute the RARE IST R1 supplementary-material experiment suite (Tables S1-S16, Fig S1)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return subprocess.call(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(ROOT / "scripts" / "run_experiments.py"),
            "--suite",
            "supplement",
            *args,
        ],
        cwd=ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())
