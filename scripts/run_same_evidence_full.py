#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRODUCER = ROOT / "experiments" / "producers" / "claude_round26_dual_envelope"
MANIFEST = ROOT / "artifacts" / "manifests" / "context_manifest.json"
FROZEN_SEED_42_REFERENCE = (
    ROOT
    / "artifacts"
    / "published"
    / "same_evidence_three_seed"
    / "seed_42_reference"
)
SEEDS = (42, 43, 44)
FAMILIES = ("SWaT", "Eadro", "GAIA", "RCAEval", "DejaVu", "PetShop", "Nezha", "WADI", "LEMMA")
LABEL_FIX_FILES = (
    "gaia__baro__s0.npz",
    "gaia__gvar__s0.npz",
    "gaia__nsigma__s0.npz",
    "gaia_evalmask_v2.npz",
    "eadro_evalmask_v2.npz",
)


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def build_steps(
    python: str,
    contexts: Path,
    timeline: Path,
    scores: Path,
    label_fix: Path,
    output: Path,
) -> list[dict[str, object]]:
    steps: list[dict[str, object]] = []
    for seed in SEEDS:
        steps.append(
            {
                "id": f"controls_seed_{seed}",
                "producer": "r52_gru_quantile.py",
                "command": [
                    python,
                    str(PRODUCER / "r52_gru_quantile.py"),
                    "--contexts",
                    str(contexts),
                    "--out",
                    str(scores / f"controls_seed_{seed}"),
                    "--manifest",
                    str(MANIFEST),
                    "--seed",
                    str(seed),
                ],
                "outputs": [str(scores / f"controls_seed_{seed}")],
            }
        )
        steps.append(
            {
                "id": f"pace_memory_expert_seed_{seed}",
                "producer": "r66_train_2branch.py",
                "command": [
                    python,
                    str(PRODUCER / "r66_train_2branch.py"),
                    "--seed",
                    str(seed),
                    "--contexts",
                    str(contexts),
                    "--out",
                    str(scores / f"pace_seed_{seed}_nolocal"),
                    "--mode",
                    "dual2",
                    "--drop",
                    "local",
                ],
                "outputs": [str(scores / f"pace_seed_{seed}_nolocal")],
            }
        )
    for seed in SEEDS:
        steps.append(
            {
                "id": f"evaluate_seed_{seed}",
                "producer": "r80_same_input_fullpanel.py",
                "command": [
                    python,
                    str(PRODUCER / "r80_same_input_fullpanel.py"),
                    "--seed",
                    str(seed),
                    "--pace-dir",
                    str(scores / f"pace_seed_{seed}_nolocal"),
                    "--baseline-dir",
                    str(scores / f"controls_seed_{seed}"),
                    "--out",
                    str(output / f"seed_{seed}"),
                ],
                "outputs": [str(output / f"seed_{seed}")],
            }
        )
    aggregate = [
        python,
        str(PRODUCER / "r81_same_evidence_three_seed.py"),
    ]
    for seed in SEEDS:
        aggregate.extend(["--seed-dir", f"{seed}={output / f'seed_{seed}'}"])
    aggregate.extend(
        [
            "--reference-dir",
            str(FROZEN_SEED_42_REFERENCE),
            "--out",
            str(output / "aggregate"),
        ]
    )
    steps.append(
        {
            "id": "aggregate_three_seeds",
            "producer": "r81_same_evidence_three_seed.py",
            "command": aggregate,
            "outputs": [str(output / "aggregate")],
        }
    )
    return steps


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(contexts: Path, timeline: Path, label_fix: Path) -> dict[str, object]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    admitted = [row for row in manifest["files"] if row["dataset_family"] in FAMILIES]
    if len(admitted) != 2012 or {row["dataset_family"] for row in admitted} != set(FAMILIES):
        raise ValueError("context manifest does not define the locked 2,012-unit panel")
    missing_contexts = [row["relative_path"] for row in admitted if not (contexts / row["relative_path"]).is_file()]
    missing_timeline = [row["stream_id"] for row in admitted if not (timeline / f"{row['stream_id']}.npz").is_file()]
    missing_label_fix = [name for name in LABEL_FIX_FILES if not (label_fix / name).is_file()]
    if missing_contexts or missing_timeline or missing_label_fix:
        messages = []
        if missing_contexts:
            messages.append(f"contexts missing={len(missing_contexts)} first={missing_contexts[:3]}")
        if missing_timeline:
            messages.append(f"timelines missing={len(missing_timeline)} first={missing_timeline[:3]}")
        if missing_label_fix:
            messages.append(f"label-fix missing={missing_label_fix}")
        raise FileNotFoundError("; ".join(messages))
    return {
        "admitted_contexts": len(admitted),
        "admitted_timelines": len(admitted),
        "label_fix_files": list(LABEL_FIX_FILES),
        "context_manifest_sha256": sha256(MANIFEST),
        "manifest_aggregate_sha256": manifest["aggregate_sha256"],
    }


def execute(steps: list[dict[str, object]], timeline: Path, label_fix: Path) -> None:
    env = os.environ.copy()
    env.update(
        {
            "PACE_REPO_ROOT": str(ROOT),
            "PACE_TIMELINE_ROOT": str(timeline),
            "PACE_CONTEXT_MANIFEST": str(MANIFEST),
            "PACE_LABEL_FIX_ROOT": str(label_fix),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    for step in steps:
        completed = subprocess.run(
            list(step["command"]),
            cwd=ROOT,
            env=env,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"{step['id']} failed with exit code {completed.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the actual r52 -> r66(drop=local) -> r80 -> r81 three-seed chain"
    )
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--label-fix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    contexts = absolute(args.contexts)
    timeline = absolute(args.timeline)
    scores = absolute(args.scores)
    label_fix = absolute(args.label_fix)
    output = absolute(args.out)
    steps = build_steps(sys.executable, contexts, timeline, scores, label_fix, output)
    if args.dry_run:
        payload = {
            "executed": False,
            "protocol": "r52 controls + r66 dual2 --drop local + r80 family-first evaluator + r81 aggregate",
            "seeds": list(SEEDS),
            "families": list(FAMILIES),
            "expected_replay_units": 2012,
            "inputs": {
                "contexts": str(contexts),
                "timeline": str(timeline),
                "label_fix": str(label_fix),
            },
            "steps": steps,
        }
        print(json.dumps(payload, indent=2) if args.json else json.dumps(payload, indent=2))
        return 0

    validation = validate_inputs(contexts, timeline, label_fix)
    scores.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    execute(steps, timeline, label_fix)
    record = {
        "executed": True,
        "validation": validation,
        "steps": steps,
        "known_nondeterminism": "r52 does not enable deterministic Torch algorithms; r80 enforces final completeness",
        "pace_method_note": "PACE-labelled input is r66 dual2 --drop local (memory expert); NPZ metadata omits the drop flag",
    }
    (output / "FULL_CHAIN_RUN.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2) if args.json else f"completed three-seed chain -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
