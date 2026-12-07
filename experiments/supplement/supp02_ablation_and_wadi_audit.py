"""Supplement Experiment 02: Companion Ten-Rule Ablation, WADI 6-Run Integer Audit, and Joint Rule Selector.

Covers Supplementary Table S6 (Panels A-C) and archived joint rule-selection table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import (  # noqa: E402
    emit_report,
    read_archive_csv,
    recompute_macro_from_curves,
    verify_archive_sha256,
)


def run() -> dict:
    verify_archive_sha256("base")
    curves = read_archive_csv("base", "data/frozen_curves/ablation_10rule_9family_curves.csv")
    ref_ab = read_archive_csv("base", "data/reference_targets/revised_10rule_ablation.csv")
    ref_fixed = read_archive_csv("base", "data/reference_targets/revised_10rule_fixed_alpha.csv")
    wadi_audit = read_archive_csv("base", "data/frozen_curves/wadi_local_6run_integer_audit.csv")
    joint_sum = read_archive_csv("base", "data/reference_targets/JOINT_SUMMARY.csv")

    # Recompute mu in {0.0, 1.0} companion 10-rule ablation rows from curves
    max_dev = 0.0
    checked = 0
    sub_ref = ref_ab[ref_ab["mu"].isin([0.0, 1.0])]
    for (proto, lam, mu), grp in sub_ref.groupby(["protocol", "lam", "mu"]):
        recomp = recompute_macro_from_curves(curves, float(lam), float(mu), str(proto))
        for _, row in grp.iterrows():
            diff = abs(recomp[str(row["rule"])] - float(row["U"]))
            max_dev = max(max_dev, diff)
            checked += 1

    assert max_dev < 1e-14 and checked > 0
    assert len(ref_fixed) >= 10

    # Verify WADI 6-run integer firing audit (Local adds 0 correct displays in all 6 checks)
    assert len(wadi_audit) == 12
    rare_w = wadi_audit[wadi_audit["method"].isin(["RARE", "Full"])].sort_values(["alpha", "seed"])
    hg_w = wadi_audit[wadi_audit["method"] == "H&G"].sort_values(["alpha", "seed"])
    delta_corr = (
        rare_w["correct_fault_fire"].to_numpy() - hg_w["correct_fault_fire"].to_numpy()
    )
    delta_wrong = (
        rare_w["wrong_fault_fire"].to_numpy() - hg_w["wrong_fault_fire"].to_numpy()
    )
    delta_norm = rare_w["normal_fire"].to_numpy() - hg_w["normal_fire"].to_numpy()
    assert int(delta_corr.max()) == 0 and int(delta_corr.min()) == 0
    assert len(joint_sum) == 16

    return {
        "experiment_id": "supp_02_ablation_and_wadi_audit",
        "suite": "supplement",
        "title": "Companion 10-rule ablation (mu=0,1, fixed alpha), WADI 6-run audit & joint selector (Table S6)",
        "status": "PASS",
        "summary": {
            "recomputed_companion_rows": checked,
            "max_abs_deviation": float(f"{max_dev:.3e}"),
            "wadi_6run_delta_correct_displays": delta_corr.tolist(),
            "wadi_6run_delta_wrong_displays_range": [int(delta_wrong.min()), int(delta_wrong.max())],
            "wadi_6run_delta_normal_fires_range": [int(delta_norm.min()), int(delta_norm.max())],
            "joint_selector_cost_rows": len(joint_sum),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
