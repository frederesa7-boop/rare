from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".tex", ".bib", ".pdf", ".aux", ".log", ".out", ".zip", ".npz"}
FORBIDDEN_PARTS = {"paper", "__pycache__", ".pytest_cache", "teacher_suggestions"}


def test_release_contains_no_manuscripts_or_large_experiment_blobs() -> None:
    violations = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or FORBIDDEN_PARTS.intersection(path.parts):
            violations.append(path.relative_to(ROOT).as_posix())
        if path.stat().st_size > 25 * 1024 * 1024:
            violations.append(path.relative_to(ROOT).as_posix())
    assert violations == []


def test_release_does_not_contain_absolute_workspace_paths_in_text() -> None:
    violations = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.stat().st_size > 2_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if "D:\\A_pythonproject" in text or "C:\\Users\\" in text:
            violations.append(path.relative_to(ROOT).as_posix())
    assert violations == []
