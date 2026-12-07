"""Main Experiment 03: Complete Ten-Rule Branch Ablation and Component Decomposition.

Covers Main Manuscript Table 6 and Figure 8.
Recomputes all 10 Boolean vote rules (Full, H&G, H&L, G&L, H&(G|L), H-only,
G-only, L-only, OR, AND) from the frozen 6,480-row 10-rule curves in the Base
archive (non-neural branches unchanged by neural training budget) and verifies
exact agreement (< 1e-14).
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

    max_dev = 0.0
    checked = 0
    sub_ref = ref_ab[np.isclose(ref_ab["mu"], 0.5)]
    for (proto, lam, mu), grp in sub_ref.groupby(["protocol", "lam", "mu"]):
        recomp = recompute_macro_from_curves(curves, float(lam), float(mu), str(proto))
        for _, row in grp.iterrows():
            rule = str(row["rule"])
            diff = abs(recomp[rule] - float(row["U"]))
            max_dev = max(max_dev, diff)
            checked += 1

    assert checked == 40, f"Expected 40 Table 6 rows (2 protos x 2 lambdas x 10 rules), got {checked}"
    assert max_dev < 1e-14

    lofo_05 = sub_ref[(sub_ref["protocol"] == "leave_one_family") & (np.isclose(sub_ref["lam"], 0.5))]
    full_u = float(lofo_05[lofo_05["rule"] == "Full"]["U"].iloc[0])
    hg_u = float(lofo_05[lofo_05["rule"] == "H&G"]["U"].iloc[0])

    return {
        "experiment_id": "main_03_branch_ablation",
        "suite": "main",
        "title": "Complete 10-rule Boolean branch ablation at mu=0.5 (Table 6, Fig 8)",
        "status": "PASS",
        "summary": {
            "recomputed_rows": checked,
            "max_abs_deviation": float(f"{max_dev:.3e}"),
            "LOFO_lam05_mu05_Full": round(full_u, 4),
            "LOFO_lam05_mu05_HG": round(hg_u, 4),
            "LOFO_lam05_mu05_Full_minus_HG": round(full_u - hg_u, 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
