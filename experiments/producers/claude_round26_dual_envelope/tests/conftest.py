from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest


@pytest.fixture
def tmp_path():
    """Keep synthetic NPZ fixtures inside the writable repository sandbox."""
    root = Path(__file__).resolve().parents[4] / ".test-work"
    root.mkdir(exist_ok=True)
    directory = root / uuid.uuid4().hex
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)
        if not any(root.iterdir()):
            root.rmdir()
