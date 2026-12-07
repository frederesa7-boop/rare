#!/usr/bin/env python3
"""Run the complete RARE IST R1 verification suite (main + supplement + all 4 standalone archives)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    rc1 = subprocess.call(
        [sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts" / "run_experiments.py"), "--suite", "all", *args],
        cwd=ROOT,
    )
    if rc1 != 0:
        return rc1
    return subprocess.call(
        [sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts" / "verify_all_archives.py")],
        cwd=ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())
