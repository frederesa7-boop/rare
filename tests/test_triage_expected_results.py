from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_triage_headline_values_and_seed_contract() -> None:
    path = ROOT / "artifacts" / "expected_results" / "triage" / "headline_metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["seeds"] == [42, 43, 44]
    assert payload["macro_active_ndu"]["0.5"] == 0.1426241172347779
    assert payload["macro_active_ndu"]["1.0"] == 0.10536713495556586
    assert payload["lofo_macro_ndu"]["0.5"] == 0.118505
    assert payload["lofo_macro_ndu"]["1.0"] == 0.084138


def test_triage_expected_results_manifest_maps_all_formal_outputs() -> None:
    path = ROOT / "artifacts" / "expected_results" / "triage" / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "triage-expected-results-v1"
    assert len(payload["files"]) >= 12
    assert {item["stage"] for item in payload["files"]} == {"main", "supplement"}
    assert all(item["path"].startswith("artifacts/expected_results/triage/") for item in payload["files"])
