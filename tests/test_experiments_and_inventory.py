"""Integration tests for the unified R1 main/supplement experiment registry and repository inventory."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestUnifiedExperimentSuiteAndInventory(unittest.TestCase):
    def test_experiment_registry_dry_run_and_list(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "scripts/run_experiments.py", "--suite", "all", "--dry-run", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "DRY_RUN")
        self.assertEqual(data["count"], 11)

    def test_verify_repository_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "scripts/verify_repository.py", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["errors"], [])
        self.assertEqual(data["main_experiments"], 5)
        self.assertEqual(data["supplement_experiments"], 6)


if __name__ == "__main__":
    unittest.main()
