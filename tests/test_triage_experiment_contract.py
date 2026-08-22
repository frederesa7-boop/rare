from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_IDS = {
    "triage_primary_ndu",
    "triage_lambda1_matrix",
    "triage_exact_root",
    "triage_secondary_outcomes",
    "triage_event_horizon",
    "triage_lofo_fixed_point",
    "triage_aggregation_sensitivity",
    "triage_pareto",
    "triage_reference_controls",
    "triage_reference_disagreement",
    "triage_same_evidence",
    "triage_ablation_no_gate",
    "triage_ablation_no_query",
    "triage_ablation_pooled_history",
    "triage_window_sensitivity",
    "triage_paired_inference",
    "triage_loss_decomposition",
    "triage_failure_examples",
    "triage_cost_profile",
    "triage_calibration_audit",
    "triage_backbone_contract",
    "triage_active_per_family_prices",
    "triage_fixed_q99_boundary",
}


def test_latest_triage_experiment_registry_covers_main_and_supplement() -> None:
    path = ROOT / "configs" / "triage_experiments.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["experiments"]
    by_id = {row["id"]: row for row in rows}
    assert set(by_id) == EXPECTED_IDS
    assert {row["stage"] for row in rows} == {"main", "supplement"}
    assert {row["capability"] for row in rows} <= {"verify", "replay", "full"}
    assert all(row["artifact"] for row in rows)
    assert all(row["command"] for row in rows)


def test_triage_registry_records_paper_scope() -> None:
    payload = json.loads(
        (ROOT / "configs" / "triage_experiments.json").read_text(encoding="utf-8")
    )
    assert payload["families"] == [
        "SWaT",
        "WADI",
        "Eadro",
        "GAIA",
        "RCAEval",
        "DejaVu",
        "PetShop",
        "Nezha",
        "LEMMA-RCA",
    ]
    assert payload["seeds"] == [42, 43, 44]
    assert payload["alpha_count"] == 24
    assert payload["alarm_prices"] == [0.2, 0.5, 1.0]
