from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_experiments.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_triage_suite_dry_run_lists_every_formal_node() -> None:
    completed = _run("--suite", "all", "--dry-run", "--json")
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    ids = {row["id"] for row in payload["plan"]}
    assert "triage_primary_ndu" in ids
    assert "triage_fixed_q99_boundary" in ids
    assert len(ids) == len(payload["plan"])


def test_triage_verify_mode_fails_closed_when_artifact_is_missing(tmp_path: Path) -> None:
    source = ROOT / "artifacts" / "expected_results" / "triage" / "headline_metrics.json"
    backup = tmp_path / source.name
    backup.write_bytes(source.read_bytes())
    source.unlink()
    try:
        completed = _run("--suite", "main", "--mode", "verify")
        assert completed.returncode != 0
        assert "missing" in completed.stderr.lower() or "missing" in completed.stdout.lower()
    finally:
        source.write_bytes(backup.read_bytes())
