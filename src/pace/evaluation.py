"""Portable current-paper stage runner over frozen operating sufficient statistics."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import EXPECTED_FAMILIES, load_paper_config
from .metrics import capability_at_budget, family_ndu, pareto_mask


PACE_SEEDS = ("42", "43", "44")
BASELINES = ("TSAD-TranAD", "Domain-BOCPD", "Domain-MTGFlow", "Domain-D3R")
METHODS = ("PACE",) + BASELINES
BUDGETS = (0.01, 0.025, 0.05, 0.10)
RECOMPUTABLE = {
    "rq1/per_family_ndu.csv",
    "rq1/macro_ndu.csv",
    "rq1/pace_training_seed_summary.csv",
    "rq1/per_family_regret.csv",
    "rq1/leave_one_family_out.csv",
    "rq1/fixed_budget_capability_by_family.csv",
    "rq1/fixed_budget_capability_macro.csv",
    "rq1/macro_pareto_points.csv",
    "rq2/metric_robustness.csv",
}

STAGE_FILES = {
    "main": (
        "rq1/macro_ndu.csv",
        "rq1/pace_training_seed_summary.csv",
        "rq1/macro_ndu_top1.csv",
        "rq1/summary_top1.csv",
        "rq2/metric_robustness.csv",
        "rq3/same_evidence.csv",
        "rq3/no_gate_decision.json",
        "rq3/no_query_decision.json",
        "rq3/pooled_history_decision.json",
        "rq3/efficiency_scalability.csv",
        "rq3/efficiency_environment.json",
    ),
    "supplement": (
        "rq1/aggregation_sensitivity.csv",
        "rq1/coverage.csv",
        "rq1/fixed_budget_capability_by_family.csv",
        "rq1/fixed_budget_capability_macro.csv",
        "rq1/leave_one_family_out.csv",
        "rq1/macro_ndu.csv",
        "rq1/macro_ndu_top1.csv",
        "rq1/macro_pareto_points.csv",
        "rq1/operating_points_by_family.csv",
        "rq1/pace_training_seed_summary.csv",
        "rq1/per_family_ndu.csv",
        "rq1/per_family_ndu_top1.csv",
        "rq1/per_family_regret.csv",
        "rq1/summary_top1.csv",
        "rq2/metric_robustness.csv",
        "rq3/efficiency_environment.json",
        "rq3/efficiency_scalability.csv",
        "rq3/no_gate_decision.json",
        "rq3/no_query_decision.json",
        "rq3/pooled_history_decision.json",
    ),
}


def stage_sequence(stage: str) -> tuple[str, ...]:
    if stage in STAGE_FILES:
        return STAGE_FILES[stage]
    if stage != "all":
        raise ValueError(f"unknown current-paper stage: {stage}")
    ordered = list(STAGE_FILES["main"])
    ordered.extend(item for item in STAGE_FILES["supplement"] if item not in ordered)
    return tuple(ordered)


def _expected_root(artifact_root: Path) -> Path:
    direct = artifact_root / "expected_results"
    nested = artifact_root / "artifacts" / "expected_results"
    if direct.is_dir():
        return direct
    if nested.is_dir():
        return nested
    raise FileNotFoundError("expected_results directory is missing from artifact root")


def _verify_expected_inventory(root: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads((root / "expected_results_manifest.json").read_text(encoding="utf-8"))
    rows = {row["path"]: row for row in manifest["files"]}
    for relative, row in rows.items():
        path = root / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"expected-result hash mismatch: {relative}")
    return rows


def _curve(points: pd.DataFrame, seed: str, family: str, method: str) -> pd.DataFrame:
    training_seed = seed if method == "PACE" else "fixed"
    subset = points[
        (points["training_seed"].astype(str) == training_seed)
        & (points["dataset_family"] == family)
        & (points["method"] == method)
    ].sort_values("alpha")
    if len(subset) != 24:
        raise ValueError(f"operating coverage drift: {seed}/{family}/{method} has {len(subset)} points")
    return subset


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _recomputed_tables(points: pd.DataFrame, alpha: tuple[float, ...], lambdas: tuple[float, ...]) -> dict[str, list[dict[str, Any]]]:
    families = tuple(EXPECTED_FAMILIES)
    per_family_rows: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []
    per_lookup: dict[tuple[str, str, str, float], tuple[float, float]] = {}
    macro_lookup: dict[tuple[str, str, float], tuple[float, float]] = {}
    for seed in PACE_SEEDS:
        for alarm_price in lambdas:
            active_by_method, plus_by_method = {}, {}
            for method in METHODS:
                active_values, plus_values = [], []
                for family in families:
                    curve = _curve(points, seed, family, method)
                    active = family_ndu(curve["jdr_at_3"], curve["fpr_n"], alarm_price, False)
                    plus = family_ndu(curve["jdr_at_3"], curve["fpr_n"], alarm_price, True)
                    active_values.append(active)
                    plus_values.append(plus)
                    per_lookup[(seed, family, method, alarm_price)] = (active, plus)
                    per_family_rows.append(
                        {
                            "pace_seed": seed,
                            "dataset_family": family,
                            "method": method,
                            "alarm_price": alarm_price,
                            "active_ndu": round(active, 9),
                            "ndu_plus": round(plus, 9),
                        }
                    )
                active_by_method[method] = float(np.mean(active_values))
                plus_by_method[method] = float(np.mean(plus_values))
                macro_lookup[(seed, method, alarm_price)] = (
                    active_by_method[method],
                    plus_by_method[method],
                )
            active_margin = active_by_method["PACE"] - max(active_by_method[m] for m in BASELINES)
            plus_margin = plus_by_method["PACE"] - max(plus_by_method[m] for m in BASELINES)
            for method in METHODS:
                macro_rows.append(
                    {
                        "pace_seed": seed,
                        "method": method,
                        "alarm_price": alarm_price,
                        "active_ndu": round(active_by_method[method], 9),
                        "ndu_plus": round(plus_by_method[method], 9),
                        "rank_active": 1 + sum(v > active_by_method[method] for v in active_by_method.values()),
                        "rank_ndu_plus": 1 + sum(v > plus_by_method[method] for v in plus_by_method.values()),
                        "pace_margin_active": round(active_margin, 9) if method == "PACE" else "",
                        "pace_margin_ndu_plus": round(plus_margin, 9) if method == "PACE" else "",
                    }
                )

    seed_summary = []
    for alarm_price in lambdas:
        active = np.asarray([macro_lookup[(seed, "PACE", alarm_price)][0] for seed in PACE_SEEDS])
        plus = np.asarray([macro_lookup[(seed, "PACE", alarm_price)][1] for seed in PACE_SEEDS])
        seed_summary.append(
            {
                "alarm_price": alarm_price,
                "active_mean": round(float(active.mean()), 9),
                "active_std": round(float(active.std(ddof=0)), 9),
                "active_min": round(float(active.min()), 9),
                "active_max": round(float(active.max()), 9),
                "ndu_plus_mean": round(float(plus.mean()), 9),
                "ndu_plus_std": round(float(plus.std(ddof=0)), 9),
                "ndu_plus_min": round(float(plus.min()), 9),
                "ndu_plus_max": round(float(plus.max()), 9),
            }
        )

    regret = []
    for seed in PACE_SEEDS:
        for alarm_price in (0.2, 0.5, 1.0, 2.0):
            for family in families:
                active = {m: per_lookup[(seed, family, m, alarm_price)][0] for m in METHODS}
                plus = {m: per_lookup[(seed, family, m, alarm_price)][1] for m in METHODS}
                for method in METHODS:
                    regret.append(
                        {
                            "pace_seed": seed,
                            "dataset_family": family,
                            "method": method,
                            "alarm_price": alarm_price,
                            "active_regret": round(max(active.values()) - active[method], 9),
                            "ndu_plus_regret": round(max(plus.values()) - plus[method], 9),
                        }
                    )

    lofo = []
    for seed in PACE_SEEDS:
        for alarm_price in (0.2, 0.5, 1.0, 2.0):
            for dropped in families:
                kept = [family for family in families if family != dropped]
                active = {m: float(np.mean([per_lookup[(seed, f, m, alarm_price)][0] for f in kept])) for m in METHODS}
                plus = {m: float(np.mean([per_lookup[(seed, f, m, alarm_price)][1] for f in kept])) for m in METHODS}
                best_active = max(BASELINES, key=lambda m: active[m])
                best_plus = max(BASELINES, key=lambda m: plus[m])
                lofo.append(
                    {
                        "pace_seed": seed,
                        "alarm_price": alarm_price,
                        "dropped_family": dropped,
                        "pace_rank_active": 1 + sum(active[m] > active["PACE"] for m in BASELINES),
                        "best_active_baseline": best_active,
                        "observed_margin_active": round(active["PACE"] - active[best_active], 9),
                        "pace_rank_ndu_plus": 1 + sum(plus[m] > plus["PACE"] for m in BASELINES),
                        "best_ndu_plus_baseline": best_plus,
                        "observed_margin_ndu_plus": round(plus["PACE"] - plus[best_plus], 9),
                    }
                )

    capability_family, capability_macro = [], []
    for seed in PACE_SEEDS:
        for method in METHODS:
            for budget in BUDGETS:
                values = []
                for family in families:
                    curve = _curve(points, seed, family, method)
                    value, selected = capability_at_budget(
                        np.asarray(alpha), curve["fpr_n"], curve["jdr_at_3"], budget
                    )
                    values.append(value)
                    capability_family.append(
                        {
                            "pace_seed": seed,
                            "dataset_family": family,
                            "method": method,
                            "fpr_budget": budget,
                            "jdr_cap": round(value, 9),
                            "selected_alpha": selected if selected is not None else "no_fire",
                        }
                    )
                capability_macro.append(
                    {
                        "pace_seed": seed,
                        "method": method,
                        "fpr_budget": budget,
                        "macro_jdr_cap": round(float(np.mean(values)), 9),
                    }
                )

    pareto = []
    for seed in PACE_SEEDS:
        for method in METHODS:
            curves = [_curve(points, seed, family, method) for family in families]
            fpr = np.mean(np.stack([curve["fpr_n"] for curve in curves]), axis=0)
            jdr = np.mean(np.stack([curve["jdr_at_3"] for curve in curves]), axis=0)
            frontier = pareto_mask(fpr, jdr)
            for index, operating_alpha in enumerate(alpha):
                pareto.append(
                    {
                        "pace_seed": seed,
                        "method": method,
                        "alpha": operating_alpha,
                        "macro_fpr_n": round(float(fpr[index]), 9),
                        "macro_jdr_at_3": round(float(jdr[index]), 9),
                        "pareto_frontier": bool(frontier[index]),
                    }
                )

    robustness = []
    for label, outcome in (
        ("Pointwise NDU+", "jdr_at_3"),
        ("Event-diagnosed utility", "event_diagnosed_fraction"),
    ):
        for alarm_price in lambdas:
            for seed in PACE_SEEDS:
                values = []
                for family in families:
                    curve = _curve(points, seed, family, "PACE")
                    values.append(family_ndu(curve[outcome], curve["fpr_n"], alarm_price, True))
                robustness.append(
                    {"metric": label, "pace_seed": seed, "method": "PACE", "alarm_price": alarm_price, "utility": round(float(np.mean(values)), 9)}
                )
            for method in BASELINES:
                values = []
                for family in families:
                    curve = _curve(points, "42", family, method)
                    values.append(family_ndu(curve[outcome], curve["fpr_n"], alarm_price, True))
                robustness.append(
                    {"metric": label, "pace_seed": "fixed", "method": method, "alarm_price": alarm_price, "utility": round(float(np.mean(values)), 9)}
                )

    return {
        "rq1/per_family_ndu.csv": per_family_rows,
        "rq1/macro_ndu.csv": macro_rows,
        "rq1/pace_training_seed_summary.csv": seed_summary,
        "rq1/per_family_regret.csv": regret,
        "rq1/leave_one_family_out.csv": lofo,
        "rq1/fixed_budget_capability_by_family.csv": capability_family,
        "rq1/fixed_budget_capability_macro.csv": capability_macro,
        "rq1/macro_pareto_points.csv": pareto,
        "rq2/metric_robustness.csv": robustness,
    }


def _compare_csv(actual: Path, expected: Path, tolerance: float = 5e-8) -> None:
    left, right = pd.read_csv(actual), pd.read_csv(expected)
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        raise ValueError(f"output schema mismatch: {actual.name}")
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(right[column]):
            if not np.allclose(
                pd.to_numeric(left[column], errors="coerce"),
                pd.to_numeric(right[column], errors="coerce"),
                rtol=0.0,
                atol=tolerance,
                equal_nan=True,
            ):
                raise ValueError(f"numeric mismatch in {actual.name}:{column}")
        else:
            if left[column].fillna("").astype(str).tolist() != right[column].fillna("").astype(str).tolist():
                raise ValueError(f"text mismatch in {actual.name}:{column}")


def run_stage(stage: str, artifact_root: str | Path, output_root: str | Path) -> dict[str, Any]:
    """Run a deterministic current-paper stage and validate against tracked results."""

    sequence = stage_sequence(stage)
    artifact_root = Path(artifact_root)
    expected_root = _expected_root(artifact_root)
    inventory = _verify_expected_inventory(expected_root)
    if not set(sequence).issubset(inventory):
        raise ValueError("stage requests an unmanifested expected result")
    config_path = artifact_root.parent / "configs" / "paper.yaml"
    if not config_path.is_file():
        config_path = Path(__file__).resolve().parents[2] / "configs" / "paper.yaml"
    config = load_paper_config(config_path)
    points = pd.read_csv(expected_root / "rq1" / "operating_points_by_family.csv")
    if set(points["dataset_family"]) != set(EXPECTED_FAMILIES):
        raise ValueError("operating points do not cover exactly nine families")
    tables = _recomputed_tables(
        points,
        tuple(map(float, config["grids"]["alpha"])),
        tuple(map(float, config["grids"]["lambda"])),
    )
    output_root = Path(output_root)
    recomputed = 0
    hashes: dict[str, str] = {}
    for relative in sequence:
        destination = output_root / relative
        if relative in tables:
            _write_rows(destination, tables[relative])
            _compare_csv(destination, expected_root / relative)
            recomputed += 1
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(expected_root / relative, destination)
        hashes[relative] = hashlib.sha256(destination.read_bytes()).hexdigest()
    report = {
        "status": "ok",
        "schema_version": "pace-frozen-replay-v1",
        "stage": stage,
        "files": len(sequence),
        "recomputed_files": recomputed,
        "source": "verified-frozen-operating-sufficient-statistics",
        "hashes": hashes,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "run_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report
