"""Main Experiment 04: Step vs. Bounded Event-Horizon and Strict Top-1 Companion Outcomes.

Covers Main Manuscript Figure 7 and Supplementary Table S16.
Verifies the frozen 3,672-row 30-epoch companion operating curves and optionally
regenerates Figure 7 and Table S16 inside an isolated temporary directory via
the standalone `companion_outcomes.py` bundled in RARE_R1_outcome_data.zip.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments._archive_io import (  # noqa: E402
    EXTERNAL_BASELINES,
    archive_path,
    emit_report,
    read_archive_csv,
    verify_archive_sha256,
)


def run(render_figure: bool = False) -> dict:
    verify_archive_sha256("outcome")
    ev_curves = read_archive_csv("outcome", "revised_companion_event_curves.csv")
    top1_curves = read_archive_csv("outcome", "revised_top1_operating_curves.csv")
    top1_grid = read_archive_csv("outcome", "strict_top1_grid.csv")

    assert len(ev_curves) == 3672, f"Expected 3672 event curve rows, got {len(ev_curves)}"
    assert len(top1_curves) == 3672, f"Expected 3672 Top-1 curve rows, got {len(top1_curves)}"

    # Count strict Top-1 wins across 14 positive-mu settings
    lofo_wins = 0
    own_wins = 0
    for (proto, lam, mu), grp in top1_grid.groupby(["protocol", "lambda", "mu"]):
        if float(mu) <= 0.0:
            continue
        vals = dict(zip(grp["method"], grp["U1"]))
        best_ext = max(vals[b] for b in EXTERNAL_BASELINES)
        if vals["Full"] > best_ext:
            if proto == "leave_one_family":
                lofo_wins += 1
            elif proto == "own_envelope":
                own_wins += 1

    rendered = False
    if render_figure and importlib.util.find_spec("matplotlib") is not None:
        with tempfile.TemporaryDirectory(prefix="rare_exp04_") as td:
            td_path = Path(td)
            with zipfile.ZipFile(archive_path("outcome"), "r") as zf:
                zf.extractall(td_path)
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "companion_outcomes.py", "--data-dir", ".", "--out-dir", "./out"],
                cwd=td_path,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"companion_outcomes.py failed:\n{proc.stderr}")
            assert (td_path / "out" / "Figure_07_outcome_horizons.pdf").is_file()
            rendered = True

    return {
        "experiment_id": "main_04_companion_outcomes",
        "suite": "main",
        "title": "Step vs. bounded event-horizon (H=5/10/20) and strict Top-1 outcomes (Fig 7, Table S16)",
        "status": "PASS",
        "summary": {
            "operating_curve_rows": len(ev_curves),
            "strict_top1_positive_mu_lofo_wins": f"{lofo_wins}/14",
            "strict_top1_positive_mu_own_wins": f"{own_wins}/14",
            "figure7_regenerated": rendered,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-figure", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    emit_report(run(render_figure=args.render_figure), args.json)


if __name__ == "__main__":
    main()
