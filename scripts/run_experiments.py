#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "experiments.json"
VARIABLE = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


class RunnerError(RuntimeError):
    pass


def load_manifest() -> dict[str, Any]:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    triage_manifest = MANIFEST.with_name("triage_experiments.json")
    if triage_manifest.is_file():
        triage = json.loads(triage_manifest.read_text(encoding="utf-8"))
        for row in triage.get("experiments", []):
            stage = row["stage"]
            payload.setdefault("experiments", []).append(
                {
                    "id": row["id"],
                    "claim_ids": ["TRIAGE"],
                    "suites": [stage],
                    "title": row["id"].replace("triage_", "TRIAGE ").replace("_", " "),
                    "classification": "triage-expected-result-verification",
                    "producer": row["command"],
                    "evaluator": row["command"],
                    "config": row["artifact"],
                    "depends_on": [],
                    "verification": {"status": "triage-expected-result-verification", "checks": ["artifact_exists"], "files": [{"path": row["artifact"]}]},
                    "modes": {
                        "verify": {
                            "commands": [["{python}", "scripts/verify_triage_release.py", "--experiment", row["id"]]],
                            "inputs": [row["artifact"], "artifacts/expected_results/triage/headline_metrics.json"],
                            "outputs": [],
                        }
                    },
                }
            )
    experiments = payload.get("experiments", [])
    ids = [row.get("id") for row in experiments]
    if not experiments or len(ids) != len(set(ids)) or any(not value for value in ids):
        raise RunnerError("experiment manifest has missing or duplicate ids")
    return payload


def select_experiments(
    manifest: dict[str, Any], suite: str, only: list[str]
) -> list[dict[str, Any]]:
    all_rows = manifest["experiments"]
    by_id = {row["id"]: row for row in all_rows}
    eligible = {
        row["id"]
        for row in all_rows
        if suite == "all" or suite in row.get("suites", [])
    }
    requested = set(eligible)
    explicit = set(eligible)
    if only:
        requested_ids = {
            token.strip()
            for group in only
            for token in group.split(",")
            if token.strip()
        }
        unknown = requested_ids - eligible
        if unknown:
            raise RunnerError(
                f"--only ids are not in suite {suite}: {', '.join(sorted(unknown))}"
            )
        requested = set(requested_ids)
        explicit = set(requested_ids)

        pending = list(requested_ids)
        while pending:
            current = pending.pop()
            for dependency in by_id[current].get("depends_on", []):
                if dependency not in eligible:
                    raise RunnerError(
                        f"{current} depends on {dependency}, which is outside suite {suite}"
                    )
                if dependency not in requested:
                    requested.add(dependency)
                    pending.append(dependency)

    ordered: list[dict[str, Any]] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(experiment_id: str) -> None:
        if experiment_id in visited:
            return
        if experiment_id in visiting:
            raise RunnerError(f"cycle in experiment DAG at {experiment_id}")
        visiting.add(experiment_id)
        for dependency in by_id[experiment_id].get("depends_on", []):
            if dependency in requested:
                visit(dependency)
        visiting.remove(experiment_id)
        visited.add(experiment_id)
        row = dict(by_id[experiment_id])
        row["_implicit_dependency"] = experiment_id not in explicit
        ordered.append(row)

    for row in all_rows:
        if row["id"] in requested:
            visit(row["id"])
    return ordered


def choose_mode(row: dict[str, Any], requested: str) -> str:
    mode = "verify" if requested == "auto" else requested
    if mode not in row.get("modes", {}):
        reason = row.get("unavailable_modes", {}).get(mode, "mode is not declared")
        raise RunnerError(f"{row['id']} does not support {mode}: {reason}")
    return mode


def _values(allow_missing: bool) -> dict[str, str]:
    values = {"REPO_ROOT": str(ROOT)}
    for name, value in os.environ.items():
        if name.startswith("PACE_"):
            values[name] = value
    if allow_missing:
        return values
    return values


def expand_text(
    raw: str,
    values: dict[str, str],
    experiment_id: str,
    python: str,
    allow_missing: bool,
) -> str:
    raw = raw.replace("{experiment_id}", experiment_id).replace("{python}", python)

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in values:
            return values[name]
        if allow_missing:
            return match.group(0)
        raise RunnerError(
            f"missing environment variable {name}; see DATA.md for exact placement"
        )

    return VARIABLE.sub(replace, raw)


def repository_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def build_plan(
    rows: list[dict[str, Any]], requested_mode: str, python: str, allow_missing: bool
) -> list[dict[str, Any]]:
    values = _values(allow_missing)
    plan: list[dict[str, Any]] = []
    for row in rows:
        if (
            row.get("_implicit_dependency")
            and requested_mode not in {"auto", "verify"}
            and requested_mode not in row.get("modes", {})
            and "verify" in row.get("modes", {})
        ):
            mode = "verify"
        else:
            mode = choose_mode(row, requested_mode)
        spec = row["modes"][mode]
        commands = [
            [
                expand_text(token, values, row["id"], python, allow_missing)
                for token in command
            ]
            for command in spec.get("commands", [])
        ]
        inputs = []
        for raw in spec.get("inputs", []):
            expanded = expand_text(raw, values, row["id"], python, allow_missing)
            unresolved = bool(VARIABLE.search(expanded))
            path = repository_path(expanded) if not unresolved else None
            inputs.append(
                {
                    "path": expanded,
                    "exists": bool(path and path.exists()),
                    "kind": (
                        "directory" if path and path.is_dir() else "file" if path and path.is_file() else "missing"
                    ),
                }
            )
        outputs = [
            expand_text(raw, values, row["id"], python, allow_missing)
            for raw in spec.get("outputs", [])
        ]
        plan.append(
            {
                "id": row["id"],
                "claim_ids": row.get("claim_ids", []),
                "mode": mode,
                "classification": row["classification"],
                "depends_on": row.get("depends_on", []),
                "implicit_dependency": bool(row.get("_implicit_dependency")),
                "commands": commands,
                "inputs": inputs,
                "outputs": outputs,
            }
        )
    return plan


def validate_plan(plan: list[dict[str, Any]]) -> None:
    for row in plan:
        missing = [item["path"] for item in row["inputs"] if not item["exists"]]
        if missing:
            unresolved = sorted(
                {match.group(1) for path in missing for match in VARIABLE.finditer(path)}
            )
            if unresolved:
                raise RunnerError(
                    f"{row['id']} missing environment variable(s): {', '.join(unresolved)}; "
                    "see DATA.md for exact placement"
                )
            raise RunnerError(
                f"{row['id']} missing required input(s): {', '.join(missing)}"
            )
        for output in row["outputs"]:
            unresolved = [match.group(1) for match in VARIABLE.finditer(output)]
            if unresolved:
                raise RunnerError(
                    f"{row['id']} missing environment variable(s): {', '.join(unresolved)}; "
                    "see DATA.md for output placement"
                )


def _mamba_environments() -> list[Path]:
    try:
        completed = subprocess.run(
            ["mamba", "env", "list", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if completed.returncode != 0:
            return []
        return [Path(value) for value in json.loads(completed.stdout).get("envs", [])]
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []


def _python_in(environment: Path) -> Path:
    return environment / ("python.exe" if os.name == "nt" else "bin/python")


def resolve_python(spec: str, mamba_env: str | None) -> tuple[str, list[str]]:
    diagnostics: list[str] = []
    candidates: list[Path] = []
    if mamba_env:
        matches = [path for path in _mamba_environments() if path.name == mamba_env]
        if not matches:
            raise RunnerError(f"mamba environment not found: {mamba_env}")
        candidates.extend(_python_in(path) for path in matches)
    elif spec == "auto":
        if os.environ.get("PACE_PYTHON"):
            candidates.append(Path(os.environ["PACE_PYTHON"]))
        candidates.append(Path(sys.executable))
        candidates.extend(
            _python_in(path)
            for path in _mamba_environments()
            if path.name == "aerca_env"
        )
    elif spec == "current":
        candidates.append(Path(sys.executable))
    else:
        candidates.append(Path(spec))

    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate.resolve(strict=False)))
        if key in seen:
            continue
        seen.add(key)
        if not candidate.is_file():
            diagnostics.append(f"rejected {candidate}: executable not found")
            continue
        completed = subprocess.run(
            [str(candidate), "-c", "import json, pathlib, sys; print(sys.version.split()[0])"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if completed.returncode == 0:
            diagnostics.append(
                f"selected {candidate.resolve()} (Python {completed.stdout.strip()})"
            )
            return str(candidate.resolve()), diagnostics
        diagnostics.append(f"rejected {candidate}: interpreter probe failed")
    raise RunnerError("no usable Python interpreter; " + "; ".join(diagnostics))


def execute_plan(plan: list[dict[str, Any]], as_json: bool) -> list[dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    results = []
    for row in plan:
        command_results = []
        for command in row["commands"]:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            command_results.append(
                {
                    "command": command,
                    "returncode": completed.returncode,
                    "stdout": completed.stdout.strip(),
                    "stderr": completed.stderr.strip(),
                }
            )
            if completed.returncode != 0:
                raise RunnerError(
                    f"{row['id']} command failed ({completed.returncode}): "
                    f"{' '.join(command)}\n{completed.stderr.strip()}"
                )
            if not as_json and completed.stdout.strip():
                print(completed.stdout.strip())
        results.append({"id": row["id"], "mode": row["mode"], "commands": command_results})
    return results


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Run or inspect the PACE experiment DAG. The default suite is main and "
            "auto mode performs compact published-result verification only."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    result.add_argument("--suite", choices=("main", "supplement", "all"), default="main", help="experiment suite (default: main)")
    result.add_argument("--mode", choices=("auto", "verify", "replay", "full"), default="auto", help="execution capability; auto never starts training")
    result.add_argument("--only", action="append", default=[], metavar="ID[,ID...]", help="select experiments and their declared dependencies")
    result.add_argument("--list", action="store_true", help="list selected experiments without resolving inputs")
    result.add_argument("--dry-run", action="store_true", help="show commands, inputs, outputs, and DAG without execution")
    result.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    result.add_argument("--python", default="auto", help="auto, current, or an explicit Python executable")
    result.add_argument("--mamba-env", help="explicit mamba environment name; duplicate roots are probed")
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        manifest = load_manifest()
        rows = select_experiments(manifest, args.suite, args.only)
        if args.list:
            payload = {
                "suite": args.suite,
                "mode": args.mode,
                "experiment_ids": [row["id"] for row in rows],
                "experiments": [
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "claim_ids": row.get("claim_ids", []),
                        "suites": row.get("suites", []),
                        "classification": row["classification"],
                        "capabilities": sorted(row.get("modes", {})),
                        "producer": row["producer"],
                        "evaluator": row["evaluator"],
                    }
                    for row in rows
                ],
            }
            print(json.dumps(payload, indent=2) if args.json else "\n".join(
                f"{row['id']}: {row['title']} [{','.join(sorted(row.get('modes', {})))}]"
                for row in rows
            ))
            return 0

        display_python = "<python:auto>" if args.python == "auto" else args.python
        plan = build_plan(rows, args.mode, display_python, allow_missing=args.dry_run)
        if args.dry_run:
            payload = {"suite": args.suite, "mode": args.mode, "executed": False, "plan": plan}
            print(json.dumps(payload, indent=2) if args.json else json.dumps(payload, indent=2))
            return 0

        python, diagnostics = resolve_python(args.python, args.mamba_env)
        plan = build_plan(rows, args.mode, python, allow_missing=False)
        validate_plan(plan)
        results = execute_plan(plan, args.json)
        payload = {
            "suite": args.suite,
            "mode": args.mode,
            "executed": True,
            "python": python,
            "environment_diagnostics": diagnostics,
            "results": results,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"PACE suite {args.suite}: completed {len(results)} {plan[0]['mode'] if plan else 'verify'} nodes")
        return 0
    except RunnerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
