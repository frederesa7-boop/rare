"""Build and clean-room verify:
  1) RARE_IST_R1_30ep_Primary_20261206.zip (30-epoch primary curves, all recomputed CSVs,
     Experiment E screening ledger, and standalone clean-room verifier)
  2) Updated RARE_R1_outcome_data.zip (30-epoch companion event & strict Top-1 curves + verifier)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

OUT = Path(__file__).resolve().parent
FINAL = OUT.parent
REV = FINAL.parents[1]
MS = REV / "01_revised_manuscript"
EXP_E = FINAL / "followup_validation/new_publisher_cohort"
VENV_PY = REV / "04_clean_protocol_experiments/Prompt1/environment/.venv/Scripts/python.exe"
DEPS = REV / "04_clean_protocol_experiments/P2_rcaeval/.dependencies"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


VERIFIER_30EP = r'''"""Standalone clean-room verifier for RARE_IST_R1_30ep_Primary_20261206.zip.
Checks internal SHA-256 digests, reconstructs the 352 Table 3 utilities from the
family operating curves, checks selected S1/Table 5 values, and independently
reconstructs every S10 Panel A row from the view-by-seed SWaT curves.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOL = 1e-12
EXTERNAL = ["TranAD", "Domain-BOCPD", "MTGFlow", "D3R", "ACI", "CUSUM", "Split-conformal", "SPRT"]
FAMILIES = ["RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA"]
METHODS11 = ["Full", "H&G", "H&(G|L)", *EXTERNAL]


def verify_hashes():
    lines = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == digest, f"SHA-256 mismatch for {rel}"
    print(f"[PASS] Verified {len(lines)} internal SHA-256 digests")


def verify_swat_panel_a():
    data = ROOT / "data"
    curves = pd.read_csv(data / "swat_panelA_seed_curves_30ep.csv", dtype={"seed": str})
    rows = json.loads((data / "swat_panelA_and_0525_30ep.json").read_text(encoding="utf-8"))["panel_a"]
    primary = ["nsigma", "recovered_itransformer", "recovered_fedformer"]
    views = primary + ["AERCA", "GVAR", "causalrca", "CrGSTA"]
    groups = {"Primary three": primary, "Matched six": views[1:], "All seven": views}
    fixed_levels = {0.5: 0.0525073315, 1.0: 0.0339621066}
    assert len(rows) == 6 and {(r["grouping"], r["lam"]) for r in rows} == {
        (g, lam) for g in groups for lam in fixed_levels
    }
    for row in rows:
        lam = row["lam"]
        selected = curves.loc[curves["view"].isin(groups[row["grouping"]])].copy()
        selected["U"] = selected["jdr"] - lam * selected["fpr"]
        by_seed = selected.pivot_table(index=["method", "seed"], columns="alpha", values="U")
        assert len(by_seed.columns) == 24 and by_seed.notna().all().all()
        alpha = fixed_levels[lam]
        fixed = by_seed[alpha].groupby("method").mean()
        env = by_seed.max(axis=1).groupby("method").mean()
        rival = env.drop("Full").idxmax()
        np.testing.assert_allclose(
            [row["fixed_alpha"], row["full_fix"], row["full_env"], row["delta_ext_env"]],
            [alpha, fixed["Full"], env["Full"], env["Full"] - env[rival]], atol=TOL, rtol=0
        )
        assert row["rk_fix"] == 1 + (fixed > fixed["Full"] + TOL).sum()
        assert row["rk_env"] == 1 + (env > env["Full"] + TOL).sum()
        assert row["best_ext_env_name"] == rival
    print("[PASS] Recomputed all six SWaT Table S10 Panel A rows, ranks and margins")


def main():
    verify_hashes()
    verify_swat_panel_a()
    cdf = pd.read_csv(ROOT / "data/primary_9family_11method_curves_30ep.csv", dtype={"seed": str})
    alphas = np.sort(cdf["alpha"].unique())
    assert len(alphas) == 24 and len(cdf) == 4968
    curves = {}
    for (f, m), g in cdf.groupby(["family", "method"]):
        mats = [g[g.seed == s].sort_values("alpha")[["JDR", "FPR", "WFR"]].to_numpy() for s in sorted(g.seed.unique())]
        curves[(f, m)] = np.stack(mats, axis=0)

    # Recompute 16-cost grid and verify vs FAULT_COST_GRID_30ep.csv
    ref_grid = pd.read_csv(ROOT / "data/FAULT_COST_GRID_30ep.csv").set_index(["protocol", "lambda", "mu", "method"])["U"]
    max_dev = 0.0
    for mu in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        for lam in [0.5, 1.0]:
            for m in METHODS11:
                mr = {f: curves[(f, m)].mean(axis=0) for f in FAMILIES}
                own_vals, lofo_vals = [], []
                for f in FAMILIES:
                    tr = curves[(f, m)]
                    own_vals.append(float((tr[:, :, 0] - lam * tr[:, :, 1] - mu * tr[:, :, 2]).max(axis=1).mean()))
                    src = np.mean([mr[g] for g in FAMILIES if g != f], axis=0)
                    tu = src[:, 0] - lam * src[:, 1] - mu * src[:, 2]
                    tied = np.flatnonzero(tu >= tu.max() - TOL)
                    ch = int(min(tied, key=lambda j: (src[j, 1], alphas[j])))
                    r = mr[f][ch]
                    lofo_vals.append(float(r[0] - lam * r[1] - mu * r[2]))
                max_dev = max(max_dev, abs(np.mean(own_vals) - ref_grid.loc[("own_envelope", lam, mu, m)]))
                max_dev = max(max_dev, abs(np.mean(lofo_vals) - ref_grid.loc[("leave_one_family", lam, mu, m)]))
    assert max_dev <= 1e-12, f"Max grid dev {max_dev}"
    print(f"[PASS] Recomputed 352 cells of 16-cost grid: max deviation = {max_dev:.3e}")

    # Spot-verify primary headline counts
    s1 = pd.read_csv(ROOT / "data/stats_pairs_30ep.csv")
    assert (s1["holm_p_16"] > 0.05).all()
    assert abs(s1[s1.protocol == "leave_one_family"]["holm_p_16"].min() - 0.0625) < 1e-12
    minima = s1[s1.mu == 0.5].groupby("protocol")["holm_p_16"].min()
    assert minima["leave_one_family"] == 0.625 and minima["own_envelope"] == 0.125
    g5 = pd.read_csv(ROOT / "data/revised_general_metrics_macro_30ep.csv")
    f10 = g5[(g5.protocol == "leave_one_family") & (g5.lam == 1.0) & (g5.mu == 0.5) & (g5.method == "Full")].iloc[0]
    assert abs(f10["U"] - 0.045592091262086555) < 1e-12
    print("[PASS] Verified Table S1 Holm bounds, Table 5, and secondary CSV consistency")
    print("=== CLEAN-ROOM 30-EPOCH PRIMARY VERIFICATION PASSED ===")


if __name__ == "__main__":
    main()
'''


def write_release_zip(path, entries):
    # Fixed release timestamp keeps the manuscript's SHA-256 stable on rebuild.
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in sorted(entries):
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 6, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def build_30ep_primary_zip():
    zip_path = MS / "RARE_IST_R1_30ep_Primary_20261206.zip"
    data_files = [
        "primary_9family_11method_curves_30ep.csv",
        "FAULT_COST_GRID_30ep.csv",
        "revised_per_family_matrix_30ep.csv",
        "revised_stratifications_30ep.csv",
        "stats_pairs_30ep.csv",
        "stats_summary_30ep.csv",
        "grid_scores_30ep.csv",
        "table_s2_panelB_repriced_mu0_30ep.csv",
        "table_s2_panelC_30ep.csv",
        "revised_general_metrics_macro_30ep.csv",
        "revised_general_metrics_family_30ep.csv",
        "revised_general_metrics_kendall_30ep.csv",
        "revised_matched_fpr_family_30ep.csv",
        "revised_matched_fpr_macro_30ep.csv",
        "revised_nominal_vs_realized_fpr_30ep.csv",
        "TRANSFER_FOLDS_30ep.csv",
        "TRANSFER_SUMMARY_30ep.csv",
        "software5_folds_30ep.csv",
        "swat_dual_cost_30ep.csv",
        "swat_panelA_seed_curves_30ep.csv",
        "swat_panelA_and_0525_30ep.json",
    ]
    exp_e_files = [
        ("data/exp_e_screening/SCREENING_TABLE_E.csv", EXP_E / "SCREENING_TABLE_E.csv"),
        ("data/exp_e_screening/PROTOCOL_E_TERMINATION_SEAL.json", EXP_E / "PROTOCOL_E_TERMINATION_SEAL.json"),
    ]
    readme = (
        "RARE IST R1 30-Epoch Primary Rebuild & Verification Package (2026-12-06)\n"
        "=======================================================================\n"
        "Bundles the 30-epoch early-stopping 9-family x 11-method operating curves\n"
        "(TranAD, MTGFlow, D3R trained up to 30 epochs with validation patience=5 across\n"
        "all 50 fitting pools), all recomputed primary and supplementary CSV tables,\n"
        "the Experiment E pre-scoring screening ledger (Exathlon & Murphy), and a\n"
        "standalone clean-room verifier. S10 Panel A uses the included view-by-seed\n"
        "SWaT curves, price-specific fixed levels and seed-wise envelopes.\n\n"
        "Run clean-room verification:\n"
        "  python -B -X utf8 verify_30ep_primary.py\n"
    )

    entries: list[tuple[str, bytes]] = []
    entries.append(("README.txt", readme.encode("utf-8")))
    entries.append(("verify_30ep_primary.py", VERIFIER_30EP.encode("utf-8")))
    for fn in data_files:
        entries.append((f"data/{fn}", (OUT / fn).read_bytes()))
    for rel, src in exp_e_files:
        entries.append((rel, src.read_bytes()))

    sums = [f"{sha256_bytes(raw)}  {rel}" for rel, raw in sorted(entries)]
    entries.append(("SHA256SUMS.txt", ("\n".join(sums) + "\n").encode("utf-8")))

    write_release_zip(zip_path, entries)

    # Clean-room test in an empty temporary directory
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td)
        res = subprocess.run([str(VENV_PY), "-B", "-X", "utf8", str(Path(td) / "verify_30ep_primary.py")],
                             capture_output=True, text=True, check=True)
        print(res.stdout.strip())

    digest = sha256_file(zip_path)
    n_files = len(entries)
    size_kb = zip_path.stat().st_size / 1024.0
    print(f"[BUILT] {zip_path.name}: {size_kb:.1f} KB, {n_files} files, SHA-256 = {digest}")
    return dict(name=zip_path.name, sha256=digest, files=n_files, bytes=zip_path.stat().st_size)


def rebuild_outcome_zip():
    zip_path = MS / "RARE_R1_outcome_data.zip"
    backup = OUT / "backup_RARE_R1_outcome_data_1ep.zip"
    if zip_path.exists() and not backup.exists():
        shutil.copy2(zip_path, backup)

    readme = (
        "RARE IST R1 Companion Outcome Data (30-Epoch Primary Update, 2026-12-06)\n"
        "=======================================================================\n"
        "Contains the frozen 3,672-row 9-family step/event-horizon and strict Top-1\n"
        "operating curves under 30-epoch early-stopping neural baselines (TranAD,\n"
        "MTGFlow, D3R) plus the standalone script to reproduce main-paper Figure 7\n"
        "and Supplementary Table S16.\n\n"
        "Run:\n"
        "  python -B -X utf8 companion_outcomes.py --data-dir . --out-dir ./reproduced\n"
    )
    entries = [
        ("README.txt", readme.encode("utf-8")),
        ("companion_outcomes.py", (FINAL / "companion_outcomes.py").read_bytes()),
        ("revised_companion_event_curves.csv", (OUT / "revised_companion_event_curves_30ep.csv").read_bytes()),
        ("revised_top1_operating_curves.csv", (OUT / "revised_top1_operating_curves_30ep.csv").read_bytes()),
        ("strict_top1_grid.csv", (OUT / "strict_top1_grid_30ep.csv").read_bytes()),
        ("strict_top1_paired_comparisons.csv", (OUT / "strict_top1_paired_comparisons_30ep.csv").read_bytes()),
    ]
    sums = [f"{sha256_bytes(raw)}  {rel}" for rel, raw in sorted(entries)]
    entries.append(("SHA256SUMS.txt", ("\n".join(sums) + "\n").encode("utf-8")))

    write_release_zip(zip_path, entries)

    # Clean-room test in an empty temporary directory
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td)
        import os
        env = dict(os.environ)
        env["PYTHONPATH"] = str(DEPS)
        out_sub = Path(td) / "reproduced"
        subprocess.run(
            [str(VENV_PY), "-B", "-X", "utf8", str(Path(td) / "companion_outcomes.py"),
             "--data-dir", td, "--out-dir", str(out_sub)],
            capture_output=True, text=True, check=True, env=env,
        )
        assert (out_sub / "Figure_07_outcome_horizons.pdf").exists()
        assert (out_sub / "table_s16_companion_outcomes.tex").exists()
        print("[PASS] Clean-room outcome ZIP reproduced Figure 7 & Table S16 cleanly!")

    digest = sha256_file(zip_path)
    print(f"[BUILT] {zip_path.name}: {zip_path.stat().st_size/1024.0:.1f} KB, {len(entries)} files, SHA-256 = {digest}")
    return dict(name=zip_path.name, sha256=digest, files=len(entries), bytes=zip_path.stat().st_size)


def main():
    meta = dict(primary_30ep=build_30ep_primary_zip(), outcome=rebuild_outcome_zip())
    (OUT / "archive_manifest_20261206.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
