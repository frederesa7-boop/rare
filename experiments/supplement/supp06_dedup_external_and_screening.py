"""Supplement Experiment 06: Post-Hoc Deduplication, Power/MDE, 3-System External Check, and Zero-Overlap Screening.

Covers Supplementary Table S15, Section 7.4 power/MDE tables, archived 3-system
external software check (Section 6.2 & Supplement Section 8), and Experiment E
Exathlon/Murphy pre-scoring screening seal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import (  # noqa: E402
    emit_report,
    read_archive_csv,
    read_archive_json,
    verify_archive_sha256,
)


def run() -> dict:
    verify_archive_sha256("addendum")
    verify_archive_sha256("primary_30ep")

    # Table S15: 5-minute deduplication sweep & matched-burden LOFO
    win_sweep = read_archive_csv("addendum", "data/dedup_control/window_sensitivity_table.csv")
    mb_folds = read_archive_csv("addendum", "data/dedup_control/matched_burden_lofo_folds.csv")
    mb_sum = read_archive_csv("addendum", "data/dedup_control/matched_burden_summary.csv")
    # Power / MDE + 3-system external check
    power_tbl = read_archive_csv("addendum", "data/exp_b_inference/power_design_table.csv")
    mde_tbl = read_archive_csv("addendum", "data/exp_b_inference/mde_80pct_table.csv")
    ext_sum = read_archive_csv("addendum", "data/exp_b_inference/external_primary_confirmatory_summary.csv")
    dejavu_ci = read_archive_csv("addendum", "data/exp_b_inference/external_within_system_dejavu_b_153_ci.csv")
    # Experiment E zero-overlap screening (Exathlon & Murphy)
    exp_e_tbl = read_archive_csv("primary_30ep", "data/exp_e_screening/SCREENING_TABLE_E.csv")
    exp_e_seal = read_archive_json("primary_30ep", "data/exp_e_screening/PROTOCOL_E_TERMINATION_SEAL.json")

    assert len(win_sweep) > 0
    assert int(mb_sum["n_matched_folds"].max()) == 0
    assert len(mb_folds) >= 7
    assert len(power_tbl) > 0 and len(mde_tbl) > 0
    assert len(ext_sum) >= 1 and len(dejavu_ci) >= 1
    assert len(exp_e_tbl) >= 2

    return {
        "experiment_id": "supp_06_dedup_external_and_screening",
        "suite": "supplement",
        "title": "Post-hoc dedup (Table S15), power/MDE, 3-system external check & Exathlon/Murphy screening",
        "status": "PASS",
        "summary": {
            "S15_window_sweep_rows": len(win_sweep),
            "S15_matched_burden_folds_matched": "0/7",
            "power_design_rows": len(power_tbl),
            "mde_80pct_rows": len(mde_tbl),
            "external_3system_rows": len(ext_sum),
            "exp_e_screened_candidates": len(exp_e_tbl),
            "exp_e_termination_status": exp_e_seal.get("status", exp_e_seal.get("decision", "TERMINATED_N0")),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
