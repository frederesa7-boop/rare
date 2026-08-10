from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_experiments.py"

# Keep a normal local test run from polluting the release tree before the
# repository-hygiene test inspects it. Child Python processes inherit this.
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True


def _remove_stale_runtime_artifacts() -> None:
    for directory in sorted(
        (
            path
            for path in ROOT.rglob("*")
            if path.is_dir() and path.name in {".pytest_cache", "__pycache__"}
        ),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        shutil.rmtree(directory, ignore_errors=True)


_remove_stale_runtime_artifacts()


@pytest.fixture
def tmp_path():
    root = ROOT / ".test-work"
    root.mkdir(exist_ok=True)
    directory = root / uuid.uuid4().hex
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)
        if not any(root.iterdir()):
            root.rmdir()


@pytest.fixture
def run_cli_process():
    def invoke(*args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        for name in (
            "PACE_CONTEXT_ROOT",
            "PACE_LABEL_FIX_ROOT",
            "PACE_REPLAY_ROOT",
            "PACE_RESULT_ROOT",
            "PACE_SCORE_ROOT",
            "PACE_TIMELINE_ROOT",
        ):
            env.pop(name, None)
        return subprocess.run(
            [sys.executable, str(RUNNER), *args],
            cwd=ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

    return invoke


@pytest.fixture
def run_cli(run_cli_process):
    def invoke(*args: str) -> dict:
        completed = run_cli_process(*args)
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    return invoke
