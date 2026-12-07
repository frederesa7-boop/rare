#!/usr/bin/env python3
"""Unified CLI runner for the RARE IST R1 (30-epoch) main and supplement suites.

Examples:
    python -B -X utf8 scripts/run_experiments.py --list
    python -B -X utf8 scripts/run_experiments.py --suite main
    python -B -X utf8 scripts/run_experiments.py --suite supplement
    python -B -X utf8 scripts/run_experiments.py --suite all --json
    python -B -X utf8 scripts/run_experiments.py --only main_01_primary_cost_grid
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "configs" / "experiments.json"


def load_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def select_nodes(registry: dict, suite: str, only: list[str] | None) -> list[dict]:
    by_id = {item["id"]: item for item in registry["experiments"]}
    if only:
        unknown = [nid for nid in only if nid not in by_id]
        if unknown:
            raise SystemExit(f"Unknown experiment id(s): {', '.join(unknown)}")
        return [by_id[nid] for nid in only]
    if suite == "all":
        ids = registry["suites"]["main"] + registry["suites"]["supplement"]
    else:
        ids = registry["suites"][suite]
    return [by_id[nid] for nid in ids]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("main", "supplement", "all"), default="main")
    parser.add_argument("--only", nargs="+", help="Run only specific experiment node IDs.")
    parser.add_argument("--list", action="store_true", help="List registered experiments and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    args = parser.parse_args()

    registry = load_registry()
    if args.list:
        if args.json:
            print(json.dumps(registry["experiments"], indent=2))
        else:
            for item in registry["experiments"]:
                targets = ", ".join(item["paper_targets"])
                print(f"[{item['suite']:<10}] {item['id']:<42} -> {targets}")
        return 0

    nodes = select_nodes(registry, args.suite, args.only)
    results = []
    t_all = time.perf_counter()

    for node in nodes:
        cmd = [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / node["script"]), "--json"]
        if args.dry_run:
            results.append({"id": node["id"], "suite": node["suite"], "status": "DRY_RUN", "command": cmd})
            if not args.json:
                print(f"[DRY-RUN] {node['id']}: {' '.join(cmd)}")
            continue
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            if not args.json:
                print(f"[FAIL] {node['id']} ({elapsed:.2f}s)\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            else:
                print(
                    json.dumps(
                        {
                            "status": "FAIL",
                            "failed_id": node["id"],
                            "returncode": proc.returncode,
                            "stderr": proc.stderr,
                        },
                        indent=2,
                    )
                )
            return proc.returncode
        payload = json.loads(proc.stdout)
        payload["elapsed_seconds"] = elapsed
        results.append(payload)
        if not args.json:
            print(f"[PASS] {node['id']:<42} ({elapsed:5.2f}s)  {', '.join(node['paper_targets'])}")

    total_elapsed = round(time.perf_counter() - t_all, 3)
    if args.json:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN" if args.dry_run else "PASS",
                    "suite": args.suite,
                    "count": len(results),
                    "elapsed_seconds": total_elapsed,
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(f"\nCompleted {len(results)} experiment(s) in {total_elapsed:.2f}s (suite={args.suite}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
