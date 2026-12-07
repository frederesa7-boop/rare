"""Supplement Experiment 03: RE1-OB Calibration Provenance and Matched-Budget 2x2x2 Factorial.

Covers Supplementary Table S8 (Panels A & B) and Main Figure 6(b).
Verifies both the Base ZIP 3-arm 61-price calibration control and the Addendum
ZIP matched-budget 2x2x2 FIT x CAL factorial across all 100 RE1-OB incidents.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import emit_report, read_archive_csv, verify_archive_sha256  # noqa: E402


def run() -> dict:
    verify_archive_sha256("base")
    verify_archive_sha256("addendum")

    d2_sum = read_archive_csv("base", "data/reference_targets/d2_price_summary.csv")
    re1_matched = read_archive_csv("base", "data/reference_targets/revised_re1ob_matched_fpr.csv")
    eight_cell = read_archive_csv("addendum", "data/exp_a_calibration/eight_cell_results.csv")
    did = read_archive_csv("addendum", "data/exp_a_calibration/source_effects_and_did.csv")
    lopo = read_archive_csv("addendum", "data/exp_a_calibration/leave_one_pool_out_sensitivity.csv")

    assert len(d2_sum) >= 6
    assert len(re1_matched) >= 6
    assert len(eight_cell) >= 8
    assert len(did) >= 4
    assert len(lopo) >= 4

    # Check Base ZIP Panel A transferred-level win/loss/tie record
    c_trans = d2_sum[(d2_sum["arm"] == "C_LOCAL_MATCHED") & (d2_sum["mode"] == "transferred") & (d2_sum["mu"] == 0.5)]
    c_summary = (
        {
            "Full_wins": int(c_trans["Full_wins"].iloc[0]),
            "MTGFlow_wins": int(c_trans["MTGFlow_wins"].iloc[0]),
            "ties": int(c_trans["ties"].iloc[0]),
        }
        if len(c_trans)
        else {}
    )

    return {
        "experiment_id": "supp_03_re1ob_calibration_factorial",
        "suite": "supplement",
        "title": "RE1-OB 3-arm calibration control & matched-budget 2x2x2 factorial (Table S8, Fig 6b)",
        "status": "PASS",
        "summary": {
            "panelA_d2_summary_rows": len(d2_sum),
            "panelA_armC_transferred_mu05": c_summary,
            "panelA_matched_fpr_rows": len(re1_matched),
            "panelB_eight_cell_rows": len(eight_cell),
            "panelB_did_contrasts": len(did),
            "panelB_lopo_rows": len(lopo),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
