from __future__ import annotations

import json
import subprocess
import sys

from conftest import ROOT


def test_default_suite_is_main_only(run_cli) -> None:
    payload = run_cli("--list", "--json")

    assert payload["suite"] == "main"
    assert payload["experiment_ids"]
    assert all("main" in row["suites"] for row in payload["experiments"])
    assert not any(row["id"].startswith("supp_") for row in payload["experiments"])


def test_supplement_and_all_are_explicit_distinct_selections(run_cli) -> None:
    main = run_cli("--suite", "main", "--list", "--json")
    supplement = run_cli("--suite", "supplement", "--list", "--json")
    combined = run_cli("--suite", "all", "--list", "--json")

    main_ids = set(main["experiment_ids"])
    supplement_ids = set(supplement["experiment_ids"])
    all_ids = set(combined["experiment_ids"])
    assert main_ids
    assert supplement_ids
    assert main_ids != supplement_ids
    assert all_ids == main_ids | supplement_ids
    assert main_ids < all_ids
    assert supplement_ids < all_ids


def test_dry_run_reports_exact_dag_without_execution(run_cli) -> None:
    payload = run_cli("--suite", "main", "--dry-run", "--json")

    assert payload["suite"] == "main"
    assert payload["executed"] is False
    assert payload["plan"]
    for row in payload["plan"]:
        assert row["mode"] == "verify"
        assert row["commands"]
        assert "inputs" in row
        assert "outputs" in row
        assert "depends_on" in row


def test_explicit_replay_fails_fast_when_required_root_is_missing(
    run_cli_process,
) -> None:
    completed = run_cli_process(
        "--suite",
        "main",
        "--mode",
        "replay",
        "--only",
        "primary_ndu",
    )

    assert completed.returncode != 0
    assert "PACE_REPLAY_ROOT" in completed.stderr
    assert "missing" in completed.stderr.lower()


def test_help_documents_default_and_safety_modes(run_cli_process) -> None:
    completed = run_cli_process("--help")

    assert completed.returncode == 0
    assert "default: main" in completed.stdout
    assert "--suite" in completed.stdout
    assert "--list" in completed.stdout
    assert "--dry-run" in completed.stdout
    assert "--mode" in completed.stdout


def test_alignment_verifier_reports_unbundled_provenance_gap(run_cli_process) -> None:
    completed = run_cli_process(
        "--suite",
        "supplement",
        "--only",
        "supp_alignment_audit",
        "--json",
    )

    assert completed.returncode == 0, completed.stderr
    assert "provenance-only-known-gap" in completed.stdout


def test_code_only_release_has_no_manuscript_runtime_dependency(
    run_cli_process,
) -> None:
    paper = ROOT / "paper"
    assert not paper.exists() or not any(path.is_file() for path in paper.rglob("*"))
    assert not (ROOT / "artifacts" / "manifests" / "paper_source_manifest.csv").exists()

    manifest = json.loads((ROOT / "configs" / "experiments.json").read_text("utf-8"))
    assert "paper/" not in json.dumps(manifest)

    for experiment_id in ("primary_ndu", "supp_alignment_audit"):
        completed = run_cli_process(
            "--suite",
            "all",
            "--only",
            experiment_id,
            "--json",
        )
        assert completed.returncode == 0, completed.stderr


def test_same_evidence_full_dry_run_expands_the_real_ten_step_chain() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_same_evidence_full.py"),
            "--contexts",
            "contexts",
            "--timeline",
            "timeline",
            "--scores",
            "scores",
            "--label-fix",
            "label-fix",
            "--out",
            "outputs",
            "--dry-run",
            "--json",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["executed"] is False
    assert len(payload["steps"]) == 10
    assert [row["producer"] for row in payload["steps"]].count("r52_gru_quantile.py") == 3
    assert [row["producer"] for row in payload["steps"]].count("r66_train_2branch.py") == 3
    assert [row["producer"] for row in payload["steps"]].count("r80_same_input_fullpanel.py") == 3
    assert payload["steps"][-1]["producer"] == "r81_same_evidence_three_seed.py"
    aggregate_command = payload["steps"][-1]["command"]
    reference_index = aggregate_command.index("--reference-dir") + 1
    assert aggregate_command[reference_index].endswith(
        "artifacts\\published\\same_evidence_three_seed\\seed_42_reference"
    ) or aggregate_command[reference_index].endswith(
        "artifacts/published/same_evidence_three_seed/seed_42_reference"
    )
    assert aggregate_command[reference_index] != str(ROOT / "outputs" / "seed_42")


def test_unified_runner_allows_verify_only_dependencies_for_selected_full_node(
    run_cli,
) -> None:
    payload = run_cli(
        "--suite",
        "main",
        "--mode",
        "full",
        "--only",
        "same_evidence_three_seed",
        "--dry-run",
        "--json",
    )

    by_id = {row["id"]: row for row in payload["plan"]}
    assert by_id["panel_protocol"]["mode"] == "verify"
    assert by_id["same_evidence_three_seed"]["mode"] == "full"
