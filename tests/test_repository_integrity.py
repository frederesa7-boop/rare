from __future__ import annotations

import json
import subprocess
import sys

from conftest import ROOT


def test_experiment_manifest_covers_every_authoritative_claim() -> None:
    payload = json.loads((ROOT / "configs" / "experiments.json").read_text("utf-8"))
    observed = {
        claim
        for experiment in payload["experiments"]
        for claim in experiment["claim_ids"]
    }
    assert observed == {f"C{number:02d}" for number in range(1, 13)}


def test_repository_verifier_proves_all_release_gates() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_repository.py"), "--json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "pass"
    assert payload["checks"]["paper_dependency_closure"]["included"] is False
    assert payload["checks"]["paper_dependency_closure"]["missing"] == []
    assert payload["checks"]["claim_coverage"]["missing"] == []
    assert payload["checks"]["manifest_path_closure"]["missing"] == []
    assert payload["checks"]["github_hygiene"]["forbidden_files"] == []
    assert payload["checks"]["github_hygiene"]["large_files"] == []
    assert payload["checks"]["github_hygiene"]["private_paths"] == []
    assert payload["checks"]["scientific_references"]["seed_42_exact"] is True
    assert payload["checks"]["scientific_references"]["three_seed_exact"] is True
