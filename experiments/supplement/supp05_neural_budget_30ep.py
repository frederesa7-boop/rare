"""Supplement Experiment 05: Full Nine-Family 30-Epoch Neural Training-Budget Audit.

Covers Supplementary Table S14 comparing 30-epoch validation early-stopping
neural baselines (TranAD, MTGFlow, D3R across all 50 FIT pools = 150 fits)
against the compact 1-2 epoch baseline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import emit_report, read_archive_csv, verify_archive_sha256  # noqa: E402


def run() -> dict:
    verify_archive_sha256("addendum")
    pools = read_archive_csv("addendum", "data/neural_budget_30ep/all50_pool_summary.csv")
    macro16 = read_archive_csv("addendum", "data/neural_budget_30ep/macro_9family_30ep_16costs.csv")
    macro61 = read_archive_csv("addendum", "data/neural_budget_30ep/macro_9family_30ep_61lambda.csv")

    assert len(pools) == 150, f"Expected 150 pool fits (50 pools x 3 neural models), got {len(pools)}"
    n_pass = int((pools["status"].astype(str).str.upper() == "PASS").sum())
    assert n_pass == 150, f"Expected 150/150 PASS fits, got {n_pass}"
    assert pools["p2_pool_name"].nunique() == 50
    assert len(macro16) >= 352
    assert len(macro61) > 0

    return {
        "experiment_id": "supp_05_neural_budget_30ep",
        "suite": "supplement",
        "title": "30-epoch early-stopping vs. compact 1-2 ep neural training-budget audit (Table S14)",
        "status": "PASS",
        "summary": {
            "total_fit_pools": int(pools["p2_pool_name"].nunique()),
            "neural_fits_passed": f"{n_pass}/150",
            "methods": sorted(pools["method"].unique().tolist()),
            "macro_16cost_rows": len(macro16),
            "macro_61lambda_rows": len(macro61),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
