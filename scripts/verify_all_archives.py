#!/usr/bin/env python3
"""One-command clean-room verification for all four RARE IST R1 replication archives.

Verifies exact SHA-256 digests against the manuscript declarations and unpacks
each standalone archive into an isolated temporary directory to execute its
bundled clean-room verifier without accessing any external dataset or author
workspace.

Usage:
    python -B -X utf8 scripts/verify_all_archives.py
    python -B -X utf8 scripts/verify_all_archives.py --skip-outcome-plot
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


EXPECTED_ARCHIVES = (
    (
        "RARE_IST_R1_30ep_Primary_20261206.zip",
        "ca64a2107b1b1d643d18b4e72d45acabe992cf8610d91d379f850eaf34373e8f",
        "",
        ["verify_30ep_primary.py"],
    ),
    (
        "RARE_R1_outcome_data.zip",
        "578bc5c2cff994ce3320f269dbfa88149273b1fe3f4a9de4fc604aaa69fd8a2c",
        "",
        ["companion_outcomes.py", "--data-dir", ".", "--out-dir", "./reproduced"],
    ),
    (
        "RARE_IST_R1_Replication_Package_20261204.zip",
        "e89a5d7c28f65229d063289d28017b674f13be70d74260c9d5ae956f909cea84",
        "RARE_IST_R1_Replication_Package_20261204",
        ["scripts/run_all.py"],
    ),
    (
        "RARE_IST_R1_Addendum_20261205.zip",
        "79ef028f11b187c3d2c444b4fc99b76996cb422f40766c84945e5610b9da9d6f",
        "RARE_IST_R1_Addendum_20261205",
        ["scripts/verify_addendum.py"],
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256sums_file(archives_dir: Path) -> None:
    sums_path = archives_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise SystemExit(f"Missing checksum file: {sums_path}")
    recorded: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise SystemExit(f"Malformed SHA256SUMS.txt line: {line!r}")
        recorded[parts[1]] = parts[0]
    for name, expected_sha, _, _ in EXPECTED_ARCHIVES:
        if recorded.get(name) != expected_sha:
            raise SystemExit(
                f"SHA256SUMS.txt mismatch for {name}: recorded={recorded.get(name)} expected={expected_sha}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "replication_archives",
        help="Directory containing the four standalone replication ZIP archives.",
    )
    parser.add_argument(
        "--skip-outcome-plot",
        action="store_true",
        help="Skip running companion_outcomes.py if matplotlib is not installed.",
    )
    args = parser.parse_args()

    archives_dir = args.archives_dir.resolve()
    verify_sha256sums_file(archives_dir)

    print("========================================================================")
    print("RARE IST R1 Clean-Room Verification Suite")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Archives directory: {archives_dir}")
    print("========================================================================")

    summary: list[tuple[str, str, float]] = []
    for zip_name, expected_sha, subdir, script_cmd in EXPECTED_ARCHIVES:
        zip_path = archives_dir / zip_name
        if not zip_path.is_file():
            raise SystemExit(f"FAIL: missing archive {zip_path}")

        actual_sha = sha256_file(zip_path)
        if actual_sha != expected_sha:
            raise SystemExit(
                f"FAIL: SHA-256 mismatch for {zip_name}\n"
                f"  expected: {expected_sha}\n"
                f"  actual:   {actual_sha}"
            )
        print(f"\n[SHA-256 OK] {zip_name} ({zip_path.stat().st_size:,} B)")
        print(f"             {actual_sha}")

        if args.skip_outcome_plot and zip_name == "RARE_R1_outcome_data.zip":
            summary.append((zip_name, "SHA-OK / PLOT-SKIPPED", 0.0))
            continue

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="rare_cleanroom_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_path)
            work_dir = tmp_path / subdir if subdir else tmp_path
            cmd = [sys.executable, "-B", "-X", "utf8", *script_cmd]
            print(f"[RUN] {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"FAIL: {zip_name} verifier exited with code {proc.returncode}")
            tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-6:]
            for line in tail:
                print(f"  | {line}")
            print(f"[PASS] {zip_name} verified cleanly in {elapsed:.2f}s")
            summary.append((zip_name, "PASS", elapsed))

    print("\n========================================================================")
    print("SUMMARY")
    for name, status, secs in summary:
        print(f"  {status:<22} {secs:6.2f}s  {name}")
    print("========================================================================")


if __name__ == "__main__":
    main()
