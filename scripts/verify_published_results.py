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
    manuscript = (ROOT / "paper/pace_sections/06_results.tex").read_text(encoding="utf-8")
    for token in ("0.1098", "0.0627"):
        if token not in manuscript:
            raise ValueError(f"latest manuscript does not contain primary token {token}")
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
    if record["result_sha256"].get("macro_summary.csv") != "5fcce592ffb9d1e8c155ea751a07e80fc580d1fd8cbc3b15c002453b954cf1e7":
        raise ValueError("event-horizon macro provenance mismatch")
    return {"streams": 2012, "horizons": [5, 10, 20], "invalid_scores": record["n_invalid_pace_scores"]}


def same_evidence_scope() -> dict:
    base = ROOT / "artifacts/published/same_evidence_three_seed"
    expected = {
        42: ("71c6f9d74a7dcf4b46a2d3683d466aacbf64003040d2a28b835cb80dfc93c784", "343e6e38908777df9e30b76f4390d93c93b85ebe333fa6ece3102c8d06b48c10", "caa9ffab37e2d64b91411b815ded0c58e04028cc7c2cfd095c0db63707307a73"),
        43: ("1e4153c110d1fe93c2d0eb23913db59051bd363758c499b22deb7688aba6d173", "019477e7e2db3294756c7c9e6e1c8ffa5f433bb1a150612ffebf29c54b02615a", "2bd6bc6b01751acfea82cb55975b199d3d59234cfd2cabb76ab1a633cb1140bd"),
        44: ("26b1c38e5542bb7f9ae85562f2de5b994db48c6004b33c21519ddfaa7da06cd4", "fd4ad6cc4ad47cce429d3489eca900ea89b0685c8c4bf9bd3273819f99def727", "e4957e0f58a35949be018e4263853fee09e736800db3e8c94c618e9c0a8a7ce9"),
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
    source = (ROOT / "paper/pace_sections/09_appendix_limitations.tex").read_text(encoding="utf-8")
    normalized = source.replace("{,}", ",")
    if "-8" not in normalized or "1,682" not in normalized:
        raise ValueError("alignment claims not found in authoritative supplement")
    return {"status": "provenance-only-known-gap", "raw_audit_bundled": False}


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
