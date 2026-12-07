"""Supplement Experiment 01: Multiplicity-Adjusted Inference, Price Sensitivity, Stratifications, and Matched FPR.

Covers Supplementary Tables S1, S2, S3, S4, S5, and S7.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import emit_report, read_archive_csv, verify_archive_sha256  # noqa: E402


def run() -> dict:
    verify_archive_sha256("primary_30ep")
    stats_pairs = read_archive_csv("primary_30ep", "data/stats_pairs_30ep.csv")
    grid_61 = read_archive_csv("primary_30ep", "data/grid_scores_30ep.csv")
    s2_b = read_archive_csv("primary_30ep", "data/table_s2_panelB_repriced_mu0_30ep.csv")
    s2_c = read_archive_csv("primary_30ep", "data/table_s2_panelC_30ep.csv")
    fam_mat = read_archive_csv("primary_30ep", "data/revised_per_family_matrix_30ep.csv")
    strata = read_archive_csv("primary_30ep", "data/revised_stratifications_30ep.csv")
    macro_rel = read_archive_csv("primary_30ep", "data/revised_general_metrics_macro_30ep.csv")
    kendall = read_archive_csv("primary_30ep", "data/revised_general_metrics_kendall_30ep.csv")
    matched = read_archive_csv("primary_30ep", "data/revised_matched_fpr_macro_30ep.csv")

    # Table S1: verify Holm-adjusted p-value bounds (16-test block)
    holm_col = "holm_p_16" if "holm_p_16" in stats_pairs.columns else next(c for c in stats_pairs.columns if "holm" in c.lower())
    min_holm_all = float(stats_pairs[holm_col].min())
    mu05_lofo = stats_pairs[
        (stats_pairs["protocol"] == "leave_one_family") & (np.isclose(stats_pairs["mu"], 0.5))
    ]
    mu05_own = stats_pairs[
        (stats_pairs["protocol"] == "own_envelope") & (np.isclose(stats_pairs["mu"], 0.5))
    ]
    min_holm_mu05_lofo = float(mu05_lofo[holm_col].min())
    min_holm_mu05_own = float(mu05_own[holm_col].min())
    assert min_holm_all >= 0.0625 - 1e-12
    assert np.isclose(min_holm_mu05_lofo, 0.625)
    assert np.isclose(min_holm_mu05_own, 0.125)

    # Table S2: 61-price mu=0.3 and mu=0.5 LOFO counts + Panel B + Panel C
    excl = grid_61["excluded"].fillna("none").astype(str).str.lower()
    def lofo_61_wins(mu_val: float, excluded: str = "none") -> int:
        s = grid_61[
            (excl == excluded.lower())
            & (grid_61["protocol"] == "leave_one_family")
            & (np.isclose(grid_61["mu"], mu_val))
        ]
        assert len(s) == 61
        return int((s["full_minus_external"] > 0).sum())

    # Table S3, S4, S5, S7 row integrity checks
    assert len(s2_b) == 14 and len(s2_c) >= 4
    assert fam_mat["family"].nunique() == 9
    assert strata["stratum"].nunique() >= 4
    assert len(macro_rel[macro_rel["protocol"] == "fixed_alpha_0.0525"]) >= 11
    assert len(kendall) >= 10
    assert len(matched) >= 11

    return {
        "experiment_id": "supp_01_paired_inference_and_sensitivity",
        "suite": "supplement",
        "title": "Paired Wilcoxon/Holm, 61-price & LOO sweeps, stratifications, fixed-alpha & matched FPR (Tables S1-S5, S7)",
        "status": "PASS",
        "summary": {
            "S1_min_holm_all_blocks": round(min_holm_all, 4),
            "S1_min_holm_mu05_LOFO": round(min_holm_mu05_lofo, 4),
            "S1_min_holm_mu05_own": round(min_holm_mu05_own, 4),
            "S2_lofo_61price_mu03_mu05_noGAIA": {
                "mu03_all9": f"{lofo_61_wins(0.3, 'None')}/61",
                "mu05_all9": f"{lofo_61_wins(0.5, 'None')}/61",
                "mu05_noGAIA": f"{lofo_61_wins(0.5, 'GAIA')}/61",
            },
            "S2_panelB_rows": len(s2_b),
            "S7_matched_fpr_rows": len(matched),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
