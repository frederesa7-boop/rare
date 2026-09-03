#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".cff", ".csv", ".json", ".md", ".py", ".tex", ".toml", ".txt", ".yaml", ".yml"
}
FORBIDDEN_SUFFIXES = {
    ".aux", ".bib", ".ckpt", ".log", ".npy", ".npz", ".onnx", ".out", ".pdf", ".pt", ".pth", ".safetensors", ".tar", ".tex", ".zst", ".zip"
}
FORBIDDEN_DIRS = {".git", ".pytest_cache", "__pycache__", "vendor"}
RUNTIME_EXCLUDED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".test-work",
    "__pycache__",
}
MAX_GITHUB_BYTES = 100 * 1024 * 1024
WINDOWS_ABSOLUTE = re.compile(r"(?:^|[\s'\"(])[A-Za-z]:[\\/](?![\\/])")
PRIVATE_UNIX = re.compile(r"/(?:Users|home|root)/[A-Za-z0-9_.-]+/")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def all_files() -> list[Path]:
    if (ROOT / ".git").is_dir():
        completed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        return sorted(
            ROOT / raw.decode("utf-8")
            for raw in completed.stdout.split(b"\0")
            if raw and (ROOT / raw.decode("utf-8")).is_file()
        )
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and not (set(path.relative_to(ROOT).parts) & RUNTIME_EXCLUDED_DIRS)
    )


def resolve_latex_input(raw: str) -> Path | None:
    base = ROOT / "paper" / raw
    candidates = [base]
    if not base.suffix:
        candidates.extend([base.with_suffix(".tex"), base.with_suffix(".bbl")])
    return next((path for path in candidates if path.is_file()), None)


def paper_dependency_closure() -> dict[str, Any]:
    paper = ROOT / "paper"
    documents = sorted(paper.rglob("*.tex")) if paper.is_dir() else []
    if not documents:
        return {"included": False, "missing": [], "resolved_dependencies": []}
    missing: list[str] = []
    resolved: set[str] = set()
    for document in documents:
        source = document.read_text(encoding="utf-8")
        for raw in re.findall(r"\\input\{([^}]+)\}", source):
            path = resolve_latex_input(raw)
            if path is None:
                missing.append(f"{relative(document)} -> input:{raw}")
            else:
                resolved.add(relative(path))
        for raw in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source):
            path = paper / raw
            if not path.is_file():
                missing.append(f"{relative(document)} -> figure:{raw}")
            else:
                resolved.add(relative(path))
        for group in re.findall(r"\\bibliography\{([^}]+)\}", source):
            for raw in group.split(","):
                path = paper / f"{raw.strip()}.bib"
                if not path.is_file():
                    missing.append(f"{relative(document)} -> bibliography:{raw.strip()}")
                else:
                    resolved.add(relative(path))
        for raw in re.findall(r"\\externaldocument\{([^}]+)\}", source):
            path = paper / f"{raw}.tex"
            if not path.is_file():
                missing.append(f"{relative(document)} -> externaldocument:{raw}")
            else:
                resolved.add(relative(path))
    return {
        "included": True,
        "missing": sorted(set(missing)),
        "resolved_dependencies": sorted(resolved),
    }


def claim_coverage() -> dict[str, Any]:
    payload = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    observed = {
        claim
        for experiment in payload["experiments"]
        for claim in experiment.get("claim_ids", [])
    }
    expected = {f"C{number:02d}" for number in range(1, 13)}
    mapping = (ROOT / "EXPERIMENT_TO_CODE.md").read_text(encoding="utf-8")
    documentation_missing = sorted(claim for claim in expected if claim not in mapping)
    return {
        "missing": sorted(expected - observed),
        "extra": sorted(observed - expected),
        "documentation_missing": documentation_missing,
    }


def _declared_code_paths(raw: str) -> list[str]:
    paths = []
    for segment in raw.split(";"):
        token = segment.strip().split()[0] if segment.strip() else ""
        if token.startswith(("experiments/", "scripts/", "src/", "paper/", "artifacts/")):
            paths.append(token)
    return paths


def manifest_path_closure() -> dict[str, Any]:
    payload = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    missing: list[str] = []
    checked: set[str] = set()
    for experiment in payload["experiments"]:
        for field in ("producer", "evaluator"):
            for raw in _declared_code_paths(experiment.get(field, "")):
                checked.add(raw)
                if not (ROOT / raw).is_file():
                    missing.append(f"{experiment['id']}:{field}:{raw}")
        config = experiment.get("config")
        if config and config != "none" and config.startswith(("artifacts/", "configs/", "paper/")):
            checked.add(config)
            if not (ROOT / config).exists():
                missing.append(f"{experiment['id']}:config:{config}")
        for item in experiment.get("verification", {}).get("files", []):
            raw = item["path"]
            checked.add(raw)
            if not (ROOT / raw).is_file():
                missing.append(f"{experiment['id']}:verification:{raw}")
        for mode, spec in experiment.get("modes", {}).items():
            for command in spec.get("commands", []):
                for token in command:
                    if "${" in token or "{" in token:
                        continue
                    if token.endswith(".py") and not Path(token).is_absolute():
                        checked.add(token)
                        if not (ROOT / token).is_file():
                            missing.append(f"{experiment['id']}:{mode}:command:{token}")
            if mode == "verify":
                for raw in spec.get("inputs", []):
                    if "${" not in raw:
                        checked.add(raw)
                        if not (ROOT / raw).exists():
                            missing.append(f"{experiment['id']}:{mode}:input:{raw}")

    artifact_manifest = ROOT / "artifacts/manifests/artifact_manifest.csv"
    with artifact_manifest.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = row["repository_path"]
            if raw:
                checked.add(raw)
                if not (ROOT / raw).is_file():
                    missing.append(f"artifact_manifest:{raw}")
    return {"missing": sorted(set(missing)), "checked_paths": len(checked)}


def triage_manifest_closure() -> dict[str, Any]:
    """Check every TRIAGE registry artifact and its SHA-256 manifest closure."""

    registry_path = ROOT / "configs/triage_experiments.json"
    manifest_path = ROOT / "artifacts/expected_results/triage/manifest.json"
    if not registry_path.is_file() or not manifest_path.is_file():
        return {"missing": ["configs/triage_experiments.json or triage manifest"], "checked_paths": 0}
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing: list[str] = []
    checked: set[str] = set()
    for row in registry.get("experiments", []):
        path = row["artifact"]
        checked.add(path)
        if not (ROOT / path).is_file():
            missing.append(f"{row['id']}:artifact:{path}")
    for item in manifest.get("files", []):
        path = item["path"]
        checked.add(path)
        full = ROOT / path
        if not full.is_file():
            missing.append(f"manifest:{path}")
        elif item.get("sha256") and sha256(full) != item["sha256"]:
            missing.append(f"manifest_hash:{path}")
    return {"missing": sorted(set(missing)), "checked_paths": len(checked)}


def github_hygiene() -> dict[str, Any]:
    forbidden_files: list[str] = []
    large_files: list[dict[str, object]] = []
    private_paths: list[dict[str, object]] = []
    for path in all_files():
        rel = relative(path)
        parts = set(path.relative_to(ROOT).parts)
        suffixes = "".join(path.suffixes).lower()
        if parts & FORBIDDEN_DIRS or ".egg-info" in rel or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden_files.append(rel)
        if suffixes in {".tar.gz", ".tar.zst", ".synctex.gz"}:
            forbidden_files.append(rel)
        if path.stat().st_size >= MAX_GITHUB_BYTES:
            large_files.append({"path": rel, "bytes": path.stat().st_size})
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"NOTICE", "LICENSE"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for line_number, line in enumerate(text.splitlines(), 1):
                if WINDOWS_ABSOLUTE.search(line) or PRIVATE_UNIX.search(line) or "Users\\Administrator" in line:
                    private_paths.append({"path": rel, "line": line_number})
                    break
    return {
        "forbidden_files": sorted(set(forbidden_files)),
        "large_files": large_files,
        "private_paths": private_paths,
        "max_allowed_bytes": MAX_GITHUB_BYTES - 1,
    }


def scientific_references() -> dict[str, Any]:
    base = ROOT / "artifacts/published/same_evidence_three_seed"
    seed_42_expected = {
        "by_family.csv": "8992f9a7c73dbbe966c22140e05124d1df8e7f842d732c5193e0be999c4f6327",
        "macro_summary.csv": "066c4a683a43edd22afcf6136981b75a2e96fb801960726efc04d03b4d088479",
        "family_curves.csv": "4d1f4df1bb93524fa0133dcb57d0a847afcb9bb1ddcb18e6c499484ac5acd21a",
    }
    aggregate_expected = {
        "macro_summary.csv": "d8e88b941616c8553060e517e26c0c2f4353fc5031bff0af3cb903e244f2697d",
        "family_values.csv": "32e5eea724617cd07e38e2d47eed540c6aa7e55fe5a194333977f9625b7f2ca2",
        "three_seed_summary.csv": "251eda6ed95dd01fb87c4c5dba0f22df6c9c9a7518fccc140c5c4c721701a3f7",
    }
    seed_42_exact = all(
        sha256(base / "seed_42_reference" / name) == expected
        for name, expected in seed_42_expected.items()
    )
    three_seed_exact = all(
        sha256(base / name) == expected for name, expected in aggregate_expected.items()
    )
    context_exact = sha256(ROOT / "artifacts/manifests/context_manifest.json") == "21901e54bcdb6ab2ad3c50a4b3b62df91591cf5a7246c625176994b8d39a2b66"
    return {"seed_42_exact": seed_42_exact, "three_seed_exact": three_seed_exact, "context_manifest_exact": context_exact}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PACE GitHub release hygiene and provenance")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    checks = {
        "paper_dependency_closure": paper_dependency_closure(),
        "claim_coverage": claim_coverage(),
        "manifest_path_closure": manifest_path_closure(),
        "triage_manifest_closure": triage_manifest_closure(),
        "github_hygiene": github_hygiene(),
        "scientific_references": scientific_references(),
    }
    failures = []
    if checks["paper_dependency_closure"]["missing"]:
        failures.append("paper_dependency_closure")
    if checks["claim_coverage"]["missing"] or checks["claim_coverage"]["extra"] or checks["claim_coverage"]["documentation_missing"]:
        failures.append("claim_coverage")
    if checks["manifest_path_closure"]["missing"]:
        failures.append("manifest_path_closure")
    if checks["triage_manifest_closure"]["missing"]:
        failures.append("triage_manifest_closure")
    if any(checks["github_hygiene"][key] for key in ("forbidden_files", "large_files", "private_paths")):
        failures.append("github_hygiene")
    if not all(checks["scientific_references"].values()):
        failures.append("scientific_references")
    files = all_files()
    payload = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "checks": checks,
    }
    print(json.dumps(payload, indent=2) if args.json else json.dumps(payload, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
