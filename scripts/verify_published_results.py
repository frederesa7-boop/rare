#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments.json"
FAMILIES = ("SWaT", "Eadro", "GAIA", "RCAEval", "DejaVu", "PetShop", "Nezha", "WADI", "LEMMA")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def experiment(experiment_id: str) -> dict:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    matches = [row for row in payload["experiments"] if row["id"] == experiment_id]
    if len(matches) != 1:
        raise ValueError(f"unknown experiment: {experiment_id}")
    return matches[0]


def check_hashes(spec: dict) -> list[dict[str, object]]:
    checked = []
    for item in spec["verification"].get("files", []):
        path = ROOT / item["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        expected = item.get("sha256")
        if expected and actual != expected:
            raise ValueError(f"SHA-256 mismatch for {item['path']}: {actual} != {expected}")
        checked.append({"path": item["path"], "sha256": actual})
    return checked


def context_scope() -> dict:
    manifest = json.loads((ROOT / "artifacts/manifests/context_manifest.json").read_text(encoding="utf-8"))
    admitted = [row for row in manifest["files"] if row["dataset_family"] in FAMILIES]
    if len(admitted) != 2012 or {row["dataset_family"] for row in admitted} != set(FAMILIES):
        raise ValueError("context manifest is not the locked 2,012-unit nine-family panel")
    if manifest.get("aggregate_sha256") != "f065ba0c325dbcb184d371c9976699c775bf0bcdaab99330790d2be29f40fda0":
        raise ValueError("context aggregate hash is not the published value")
    return {"admitted_units": len(admitted), "families": list(FAMILIES), "manifest_units": len(manifest["files"])}


def primary_values() -> dict:
    summary = rows(ROOT / "artifacts/published/primary/pace_training_seed_summary.csv")
    lookup = {float(row["alarm_price"]): row for row in summary}
    at_half = float(lookup[0.5]["active_mean"])
    at_one = float(lookup[1.0]["active_mean"])
    if not math.isclose(at_half, 0.109801417, abs_tol=5e-10):
        raise ValueError(f"primary lambda=0.5 mismatch: {at_half}")
    if not math.isclose(at_one, 0.062725319, abs_tol=5e-10):
        raise ValueError(f"primary lambda=1.0 mismatch: {at_one}")
    return {"lambda_0_5": at_half, "lambda_1_0": at_one}


def topk_scope() -> dict:
    data = rows(ROOT / "artifacts/published/topk/macro_ndu_topk.csv")
    observed_k = {int(row["diagnosis_k"]) for row in data}
    if 1 not in observed_k:
        raise ValueError("Top-1 sensitivity rows missing")
    seeds = {int(row["pace_seed"]) for row in data if row["method"] == "PACE" and row["pace_seed"] != "fixed"}
    if seeds != {42, 43, 44}:
        raise ValueError(f"Top-k PACE seeds mismatch: {sorted(seeds)}")
    return {"diagnosis_k": sorted(observed_k), "pace_seeds": sorted(seeds)}


def metric_scope() -> dict:
    data = rows(ROOT / "artifacts/published/metric_robustness.csv")
    metrics = {row["metric"] for row in data}
    if not {"Pointwise NDU+", "Event-diagnosed utility"}.issubset(metrics):
        raise ValueError(f"metric robustness rows incomplete: {sorted(metrics)}")
    seeds = {row["pace_seed"] for row in data if row["method"] == "PACE"}
    if seeds != {"42", "43", "44"}:
        raise ValueError(f"metric robustness PACE seeds mismatch: {sorted(seeds)}")
    return {"metrics": sorted(metrics), "pace_seeds": sorted(seeds)}


def horizon_scope() -> dict:
    record = json.loads((ROOT / "artifacts/published/event_horizon/RUN.json").read_text(encoding="utf-8"))
    if record.get("n_streams") != 2012 or record.get("families") != list(FAMILIES):
        raise ValueError("event-horizon scope mismatch")
    if record.get("horizons") != [5, 10, 20]:
        raise ValueError("event-horizon H values mismatch")
    if record["result_sha256"].get("macro_summary.csv") != "357f80a8f2c40f00d58009f2783c5405f9c28364e4f6fcfd8035e3a0f57f0401":
        raise ValueError("event-horizon macro provenance mismatch")
    return {"streams": 2012, "horizons": [5, 10, 20], "invalid_scores": record["n_invalid_pace_scores"]}


def same_evidence_scope() -> dict:
    base = ROOT / "artifacts/published/same_evidence_three_seed"
    expected = {
        42: ("8992f9a7c73dbbe966c22140e05124d1df8e7f842d732c5193e0be999c4f6327", "066c4a683a43edd22afcf6136981b75a2e96fb801960726efc04d03b4d088479", "4d1f4df1bb93524fa0133dcb57d0a847afcb9bb1ddcb18e6c499484ac5acd21a"),
        43: ("e7db3d397bb6bb80d049a4c7cb5de209b156092a6e88742eefdd062c9f820781", "ad2aa02918b9b600d3a2be1488c4801a698e2568cfe063e6db2c43e7a27e602c", "e669b8ef61614cc20079f830e56efa2833962f289f8aad09b83b4396c5f653bb"),
        44: ("cc971cfa39e272d05435526e254130ecedd163776b286e556205b5643ff8a72b", "22aed6c240914f7ebcfe0d0b5cbd0c83300ee7435ccdeaa6f61bc5e8334039be", "8895e33d012ac4624f451fadbefe2dfba84071a211420db44089f3ea040988e0"),
    }
    names = {42: "seed_42_reference", 43: "seed_43", 44: "seed_44"}
    invalid = {}
    for seed, directory_name in names.items():
        directory = base / directory_name
        run = json.loads((directory / "RUN.json").read_text(encoding="utf-8"))
        coverage = json.loads((directory / "coverage.json").read_text(encoding="utf-8"))
        if run.get("pace_seed") != seed or run.get("control_seed") != seed or run.get("n_streams") != 2012:
            raise ValueError(f"seed {seed} RUN scope mismatch")
        if coverage.get("pace_present") != 2012 or coverage.get("baseline_present") != 2012:
            raise ValueError(f"seed {seed} coverage mismatch")
        actual = tuple(sha256(directory / name) for name in ("by_family.csv", "macro_summary.csv", "family_curves.csv"))
        if actual != expected[seed]:
            raise ValueError(f"seed {seed} frozen CSV hash mismatch")
        invalid[seed] = int(run["n_invalid_scores"])

    summary = rows(base / "three_seed_summary.csv")
    if len(summary) != 18 or {row["method"] for row in summary} != {"PACE", "GRU-64", "Linear QR"}:
        raise ValueError("three-seed summary shape mismatch")
    match = [row for row in summary if row["method"] == "PACE" and row["metric"] == "active_NDU" and float(row["lambda"]) == 0.5]
    if len(match) != 1 or not math.isclose(float(match[0]["mean"]), 0.109801417024, abs_tol=1e-12):
        raise ValueError("three-seed PACE lambda=0.5 mismatch")
    return {"seeds": [42, 43, 44], "methods": ["PACE", "GRU-64", "Linear QR"], "invalid_scores": invalid, "seed_42_exact_reference": True}


def availability_scope() -> dict:
    result = same_evidence_scope()
    if result["invalid_scores"] != {42: 31, 43: 3, 44: 34}:
        raise ValueError(f"invalid-score counts mismatch: {result['invalid_scores']}")
    return {"invalid_scores_retained_as_no_fire": result["invalid_scores"]}


def ablation_scope() -> dict:
    base = ROOT / "artifacts/published/ablations"
    result = {}
    for variant in ("no_gate", "no_query", "pooled_history"):
        record = json.loads((base / variant / "SUBTRACTIVE_DECISION.json").read_text(encoding="utf-8"))
        if set(record.get("variant_by_seed", {})) != {"42", "43", "44"}:
            raise ValueError(f"{variant} does not cover seeds 42/43/44")
        if not math.isclose(float(record["incumbent_mean"]), 0.10980141733333333, abs_tol=1e-15):
            raise ValueError(f"{variant} incumbent mismatch")
        result[variant] = {"mean": record["variant_mean"], "pause": record["pause"]}
    return result


def efficiency_gap() -> dict:
    environment = json.loads((ROOT / "artifacts/published/efficiency/environment.json").read_text(encoding="utf-8"))
    source = (ROOT / "experiments/producers/claude_round26_dual_envelope/r75_efficiency_scalability.py").read_text(encoding="utf-8")
    if environment.get("torch_threads") != 2 or "torch.set_num_threads(1)" not in source:
        raise ValueError("expected one-versus-two Torch-thread provenance gap is not preserved")
    return {"published_torch_threads": 2, "producer_torch_threads": 1, "canonical_rerun": False}


def alignment_gap() -> dict:
    source = (ROOT / "docs/KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")
    if "-8" not in source or "+55" not in source:
        raise ValueError("documented alignment offsets are missing")
    return {
        "status": "provenance-only-known-gap",
        "raw_audit_bundled": False,
        "manuscript_source_bundled": False,
    }


CHECKS = {
    "context_scope": context_scope,
    "primary_values": primary_values,
    "topk_scope": topk_scope,
    "metric_scope": metric_scope,
    "horizon_scope": horizon_scope,
    "same_evidence_scope": same_evidence_scope,
    "availability_scope": availability_scope,
    "ablation_scope": ablation_scope,
    "efficiency_gap": efficiency_gap,
    "alignment_gap": alignment_gap,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify compact PACE published-result evidence")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    spec = experiment(args.experiment)
    checked = check_hashes(spec)
    details = {name: CHECKS[name]() for name in spec["verification"].get("checks", [])}
    result = {"experiment": args.experiment, "status": spec["verification"]["status"], "checked_files": checked, "details": details}
    print(json.dumps(result, indent=2) if args.json else f"{args.experiment}: {result['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
