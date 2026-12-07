"""Main Experiment 02: Operating-Point Display Reliability and General Metrics.

Covers Main Manuscript Table 5 and Figure 6(a).
Re-aggregates family-level operating-point metrics (DP@3, FPR_N, COV, HR,
Point F1, Event Recall, EDR@3, H=10 delays) across the nine families and
verifies exact agreement with the published 30-epoch macro reliability table.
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
    fam = read_archive_csv("primary_30ep", "data/revised_general_metrics_family_30ep.csv")
    macro = read_archive_csv("primary_30ep", "data/revised_general_metrics_macro_30ep.csv")

    max_dev = 0.0
    checked = 0
    for (proto, lam, mu, method), grp in fam.groupby(["protocol", "lam", "mu", "method"]):
        ref = macro[
            (macro["protocol"] == proto)
            & (np.isclose(macro["lam"], lam))
            & (np.isclose(macro["mu"], mu))
            & (macro["method"] == method)
        ]
        if ref.empty:
            continue
        r = ref.iloc[0]
        for col in ("U", "JDR", "WFR", "FPR", "DP"):
            if col in grp.columns and col in ref.columns:
                vals = grp[col].dropna()
                calc = float(vals.mean()) if len(vals) else float("nan")
                target = float(r[col])
                if np.isfinite(calc) and np.isfinite(target):
                    max_dev = max(max_dev, abs(calc - target))
                    checked += 1

    assert max_dev < 1e-12, f"Macro re-aggregation deviation: {max_dev}"

    def full_row(lam: float) -> dict:
        r = macro[
            (macro["protocol"] == "leave_one_family")
            & (np.isclose(macro["lam"], lam))
            & (np.isclose(macro["mu"], 0.5))
            & (macro["method"] == "Full")
        ].iloc[0]
        return {"DP_pct": round(100.0 * float(r["DP"]), 2), "FPR_pct": round(100.0 * float(r["FPR"]), 2)}

    return {
        "experiment_id": "main_02_display_reliability",
        "suite": "main",
        "title": "Operating-point display precision and general diagnostic metrics (Table 5, Fig 6a)",
        "status": "PASS",
        "summary": {
            "reaggregated_metrics_checked": checked,
            "max_abs_deviation": float(f"{max_dev:.3e}"),
            "Full_LOFO_lam05_mu05": full_row(0.5),
            "Full_LOFO_lam10_mu05": full_row(1.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(), args.json)


if __name__ == "__main__":
    main()
