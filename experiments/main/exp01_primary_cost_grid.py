"""Main Experiment 01: 30-Epoch 16-Cost Grid, Per-Family LOFO, and 61-Price Sensitivity.

Covers Main Manuscript Table 3, Table 4, Figure 3, Figure 4, and Figure 5.
Recomputes all 352 cost-grid cells directly from the frozen 9-family x 11-policy
30-epoch operating curves and verifies floating-point parity (< 1e-14) against
the published 30-epoch primary archive.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import (  # noqa: E402
    EXTERNAL_BASELINES,
    emit_report,
    read_archive_csv,
    recompute_macro_from_curves,
    verify_archive_sha256,
)


def run() -> dict:
    verify_archive_sha256("primary_30ep")
    curves = read_archive_csv("primary_30ep", "data/primary_9family_11method_curves_30ep.csv")
    ref_grid = read_archive_csv("primary_30ep", "data/FAULT_COST_GRID_30ep.csv")
    fam_mat = read_archive_csv("primary_30ep", "data/revised_per_family_matrix_30ep.csv")
    grid_61 = read_archive_csv("primary_30ep", "data/grid_scores_30ep.csv")

    max_dev = 0.0
    checked_cells = 0
    lofo_pos_mu_wins = 0
    own_pos_mu_wins = 0
    pos_mu_total = 0

    for (proto, lam, mu), grp in ref_grid.groupby(["protocol", "lambda", "mu"]):
        recomp = recompute_macro_from_curves(curves, float(lam), float(mu), str(proto))
        for _, row in grp.iterrows():
            m = str(row["method"])
            diff = abs(recomp[m] - float(row["U"]))
            max_dev = max(max_dev, diff)
            checked_cells += 1
        if float(mu) > 0.0:
            full_u = recomp["Full"]
            best_ext = max(recomp[b] for b in EXTERNAL_BASELINES)
            if proto == "leave_one_family":
                pos_mu_total += 1
                if full_u > best_ext:
                    lofo_pos_mu_wins += 1
            elif proto == "own_envelope" and full_u > best_ext:
                own_pos_mu_wins += 1

    assert checked_cells == 352, f"Expected 352 cells, got {checked_cells}"
    assert max_dev < 1e-14, f"Max deviation exceeded tolerance: {max_dev}"
    assert lofo_pos_mu_wins == 11 and pos_mu_total == 14
    assert own_pos_mu_wins == 14

    # Headline mu=0.5 LOFO margins (Table 3 & Table 4)
    def margin(lam: float) -> float:
        r = ref_grid[
            (ref_grid["protocol"] == "leave_one_family")
            & (np.isclose(ref_grid["lambda"], lam))
            & (np.isclose(ref_grid["mu"], 0.5))
            & (ref_grid["method"] == "Full")
        ]
        return float(r["minus_best_external"].iloc[0])

    # 61-price LOFO wins at mu=0.5 (Figure 3)
    excl = grid_61["excluded"].fillna("none").astype(str).str.lower()
    s61 = grid_61[
        (excl == "none")
        & (grid_61["protocol"] == "leave_one_family")
        & (np.isclose(grid_61["mu"], 0.5))
    ]
    wins_61_mu05 = int((s61["full_minus_external"] > 0).sum())
    assert wins_61_mu05 == 48 and len(s61) == 61

    # Table 4 family matrix row check
    t4 = fam_mat[
        (fam_mat["protocol"] == "leave_one_family")
        & (np.isclose(fam_mat["lam"], 0.5))
        & (np.isclose(fam_mat["mu"], 0.5))
    ]
    assert t4["family"].nunique() == 9

    return {
        "experiment_id": "main_01_primary_cost_grid",
        "suite": "main",
        "title": "30-epoch 16-cost macro grid, per-family LOFO, and 61-price sensitivity (Tables 3-4, Figs 3-5)",
        "status": "PASS",
        "summary": {
            "recomputed_cells": checked_cells,
            "max_abs_deviation": float(f"{max_dev:.3e}"),
            "lofo_positive_mu_wins": f"{lofo_pos_mu_wins}/{pos_mu_total}",
            "own_envelope_positive_mu_wins": f"{own_pos_mu_wins}/{pos_mu_total}",
            "lofo_margin_lam05_mu05": round(margin(0.5), 4),
            "lofo_margin_lam10_mu05": round(margin(1.0), 4),
            "lofo_61price_wins_mu05": f"{wins_61_mu05}/61",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
