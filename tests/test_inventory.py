from __future__ import annotations

import csv
import hashlib
import subprocess
import sys

from conftest import ROOT


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_inventory_and_checksum_generation_is_closed_and_verifiable(tmp_path) -> None:
    inventory = tmp_path / "inventory.csv"
    checksums = tmp_path / "SHA256SUMS.txt"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_inventory.py"),
            "--inventory",
            str(inventory),
            "--checksums",
            str(checksums),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    with inventory.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    paths = [row["path"] for row in rows]
    assert paths == sorted(paths)
    assert not any(path == ".git" or path.startswith(".git/") for path in paths)
    assert inventory.relative_to(ROOT).as_posix() not in paths
    assert checksums.relative_to(ROOT).as_posix() not in paths
    for row in rows:
        path = ROOT / row["path"]
        assert path.stat().st_size == int(row["bytes"])
        assert digest(path) == row["sha256"]

    checksum_rows = [line.split("  ", 1) for line in checksums.read_text("utf-8").splitlines()]
    checksum_map = {path: value for value, path in checksum_rows}
    inventory_rel = inventory.relative_to(ROOT).as_posix()
    assert checksum_map[inventory_rel] == digest(inventory)
    assert checksums.relative_to(ROOT).as_posix() not in checksum_map
