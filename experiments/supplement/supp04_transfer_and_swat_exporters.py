"""Supplement Experiment 04: Dual-Industrial Transfer, SWaT 7-Exporter Rebuild, Provenance, and Software-Only Transfer.

Covers Supplementary Tables S9, S10, S11, and S13 (plus Main Table 1 provenance audit).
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
    verify_archive_sha256("primary_30ep")
    verify_archive_sha256("base")
    verify_archive_sha256("addendum")

    # Table S9: dual-industrial transfer (30ep)
    transfer_sum = read_archive_csv("primary_30ep", "data/TRANSFER_SUMMARY_30ep.csv")
    # Table S10: SWaT 7-exporter rebuild (30ep)
    swat_dual = read_archive_csv("primary_30ep", "data/swat_dual_cost_30ep.csv")
    swat_panel_a = read_archive_json("primary_30ep", "data/swat_panelA_and_0525_30ep.json")
    # Table S11 & Table 1: verified 9-family ungated hits
    hits_audit = read_archive_csv("addendum", "data/stratum_and_swat/task4_nine_family_ungated_hits_audit.csv")
    # Table S13: software-only transfer (30ep + Base sensitivity + Addendum CUSUM decomposition)
    sw5_folds = read_archive_csv("primary_30ep", "data/software5_folds_30ep.csv")
    sw_sens = read_archive_csv("base", "data/reference_targets/revised_software_transfer_summary.csv")
    cusum_dec = read_archive_csv("addendum", "data/stratum_and_swat/s16_rare_vs_cusum_decomposition.csv")

    assert len(transfer_sum) >= 16
    assert len(swat_dual) >= 20
    assert len(hits_audit) == 9
    assert len(sw5_folds) > 0 and len(sw_sens) > 0 and len(cusum_dec) > 0

    return {
        "experiment_id": "supp_04_transfer_and_swat_exporters",
        "suite": "supplement",
        "title": "Dual-industrial transfer, SWaT 7-exporter rebuild, provenance & software transfer (Tables S9-S11, S13)",
        "status": "PASS",
        "summary": {
            "S9_transfer_summary_rows": len(transfer_sum),
            "S10_swat_dual_cost_rows": len(swat_dual),
            "S10_panelA_keys": sorted(swat_panel_a.keys()),
            "S11_verified_families": len(hits_audit),
            "S13_software5_30ep_rows": len(sw5_folds),
            "S13_cusum_decomp_rows": len(cusum_dec),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
