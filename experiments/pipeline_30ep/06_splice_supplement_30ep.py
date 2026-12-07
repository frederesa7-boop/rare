"""Cleanly update supplement_r1.tex with all 10 verified 30-epoch table blocks,
§1.2 30-epoch detector specifications, Table S8/S13 scope notes, Table S12 archive spec,
and Section 8 Reproducibility Locator."""
from __future__ import annotations

from pathlib import Path
import json
import re

OUT = Path(__file__).resolve().parent
BLOCKS = OUT / "supp_blocks"
MS = OUT.parents[2] / "01_revised_manuscript"
SUPP = MS / "supplement_r1.tex"

_manifest = json.loads((OUT / "archive_manifest_20261206.json").read_text(encoding="utf-8"))
_primary = _manifest["primary_30ep"]
_primary_sha = _primary["sha256"]
_outcome_sha = _manifest["outcome"]["sha256"]
SHA_30EP = r"\allowbreak ".join(_primary_sha[i:i+16] for i in range(0, len(_primary_sha), 16))
SHA_30EP_SHORT = f"{_primary_sha[:8]}...{_primary_sha[-8:]}"
SHA_OUT_SHORT = f"{_outcome_sha[:8]}...{_outcome_sha[-8:]}"


def replace_table_by_label(text: str, label: str, new_block: str) -> str:
    pattern = re.compile(
        r"\\begin\{table\}\[H\](?:(?!\\begin\{table\}).)*?\\label\{" + re.escape(label) + r"\}.*?\\end\{table\}",
        re.S,
    )
    matches = list(pattern.finditer(text))
    assert len(matches) == 1, f"Expected 1 match for {label}, got {len(matches)}"
    s, e = matches[0].span()
    return text[:s] + new_block.strip() + text[e:]


def refresh_tables(text: str) -> str:
    mapping = [
        ("tab:s1_paired_stats", "table_s1.tex"),
        ("tab:s2_price_sensitivity", "table_s2.tex"),
        ("tab:s3_family_mu05", "table_s3.tex"),
        ("tab:s4_stratifications", "table_s4.tex"),
        ("tab:s5_fixed_alpha_reliability", "table_s5.tex"),
        ("tab:s7_matched_fpr", "table_s7.tex"),
        ("tab:s9_transfer_scope", "table_s9.tex"),
        ("tab:s10_swat_rebuild", "table_s10.tex"),
        ("tab:s14_neural_budget", "table_s14.tex"),
    ]
    for lbl, fn in mapping:
        blk = (BLOCKS / fn).read_text(encoding="utf-8")
        text = replace_table_by_label(text, lbl, blk)
        print(f"[SPLICED] {lbl} <- {fn}")
    return text


def main():
    txt = SUPP.read_text(encoding="utf-8")

    # After the initial migration, refresh generated tables without replacing edited prose.
    if _primary["name"] in txt:
        updated = refresh_tables(txt)
        for info in (_primary, _manifest["outcome"]):
            digest = info["sha256"]
            full = r"\allowbreak ".join(digest[i:i+16] for i in range(0, len(digest), 16))
            short = f"{digest[:8]}...{digest[-8:]}"
            prefix = re.escape(r"\nolinkurl{" + info["name"] + "}")
            pattern = prefix + r" \(SHA-256:? \\texttt\{([^}]+)\}"
            def release_ref(match):
                previous = match.group(1)
                return match.group(0).replace(previous, short if "..." in previous else full)
            updated, count = re.subn(pattern, release_ref, updated)
            assert count == 2, f"Expected S12 and locator references to {info['name']}"
        primary_size = f"{_primary['bytes'] / 2**20:.2f}~MB, {_primary['files']} files"
        pattern = re.escape(SHA_30EP + "}; ") + r"[\d.]+~MB, \d+ files"
        updated, count = re.subn(pattern, lambda _: SHA_30EP + "}; " + primary_size, updated)
        assert count == 1, "Expected one primary archive size in Table S12"
        if updated != txt:
            SUPP.write_text(updated, encoding="utf-8")
        return

    # 1. Update Contents header (30-epoch primary, compact budget in S14)
    old_c = r"\textbf{\S7} provenance, Fig.~S1, runtime, software transfer, 30-epoch training, deduplication, and companion step/event/Top-1 outcomes (Tables~S11--S16);"
    new_c = r"\textbf{\S7} provenance, Fig.~S1, runtime, software transfer, training-budget comparison, deduplication, and companion step/event/Top-1 outcomes (Tables~S11--S16);"
    assert old_c in txt
    txt = txt.replace(old_c, new_c, 1)

    # 2. Update §1.2 detector specs to 30 epochs + validation early stopping (patience=5)
    for old_s, new_s in [
        (
            r"\item \textbf{TranAD}: Mean squared error across channels at the last step using decoder~2; window length 16, 2 epochs (fixed cap), AdamW ($\mathrm{lr}=10^{-4}$, weight decay $10^{-5}$, no gradient clipping), min-max inner scaling to $[0,1]$, up to 20,000 FIT rows (validation cap 5,000). Training loss weights decoder~1 and decoder~2 as $\frac{1}{e}\mathrm{MSE}_1 + (1-\frac{1}{e})\mathrm{MSE}_2$, so decoder~2 receives gradient weight $0$ in epoch~1 and $0.5$ in epoch~2.",
            r"\item \textbf{TranAD}: Mean squared error across channels at the last step using decoder~2; window length 16, up to 30 epochs with validation early stopping ($\mathrm{patience}=5$, checkpointing from epoch~2 so decoder~2 carries weight $1-1/e\ge 0.5$), AdamW ($\mathrm{lr}=10^{-4}$, weight decay $10^{-5}$, no gradient clipping), min-max inner scaling to $[0,1]$, up to 20,000 FIT rows (validation cap 5,000)."
        ),
        (
            r"\item \textbf{MTGFlow}: Negative log-likelihood of the current causal window; window length 8, 1 epoch (fixed cap), hidden width 32",
            r"\item \textbf{MTGFlow}: Negative log-likelihood of the current causal window; window length 8, up to 30 epochs with validation early stopping ($\mathrm{patience}=5$), hidden width 32"
        ),
        (
            r"\item \textbf{D3R}: Mean squared error of the last diffusion-reconstructed observation across channels; window length 8, 1 epoch (fixed cap), {\footnotesize\texttt{model\_dim=32}}",
            r"\item \textbf{D3R}: Mean squared error of the last diffusion-reconstructed observation across channels; window length 8, up to 30 epochs with validation early stopping ($\mathrm{patience}=5$), {\footnotesize\texttt{model\_dim=32}}"
        ),
        (
            r"Primary neural comparisons use the listed compact training budgets; Table~S14 reports a nine-family 30-epoch training-budget sensitivity study with source-normal validation early stopping across all 50 fitting pools (150 fits covering TranAD, MTGFlow, and D3R).",
            r"Primary nine-family comparisons use this 30-epoch early-stopping budget across all 50 fitting pools (150 fits covering TranAD, MTGFlow, and D3R); Table~S14 compares these primary baselines side-by-side against the compact 1--2 epoch fixed budgets (TranAD 2~ep; MTGFlow/D3R 1~ep)."
        ),
    ]:
        assert old_s in txt, f"Missing target in §1.2: {old_s[:60]}"
        txt = txt.replace(old_s, new_s, 1)

    # 3. Splice all 10 verified table blocks
    txt = refresh_tables(txt)

    # 4. Clarify Table S8 RE1-OB 1-epoch MTGFlow anchor scope
    old_s8 = r"\emph{Note:} In Panel~A, Arm~B vs.\ Arm~C isolates MTGFlow's calibration source under full-pool FIT;"
    new_s8 = r"\emph{Note:} All three RE1-OB panels retain the frozen 1-epoch MTGFlow calibration-control anchor (consistent with the archived D2 reversal; on RCAEval nine-family LOFO, 30-epoch MTGFlow changes only from $+0.0412$ to $+0.0488$). In Panel~A, Arm~B vs.\ Arm~C isolates MTGFlow's calibration source under full-pool FIT;"
    assert old_s8 in txt
    txt = txt.replace(old_s8, new_s8, 1)

    # 5. Update Table S13 note to clarify 30-epoch primary vs archived compact-budget secondary sensitivity
    old_s13 = r"Both software rows score the identical six targets; eight sources include three non-software families while five sources use only the other software families."
    new_s13 = r"Both software rows score the identical six targets under the 30-epoch primary baselines (while the secondary source-aligned sensitivity block retains the archived compact-budget sensitivity replay); eight sources include three non-software families while five sources use only the other software families."
    assert old_s13 in txt
    txt = txt.replace(old_s13, new_s13, 1)

    # 6. Update Table S12 archive listing & clean-room audit boundary
    old_s12_row = r"Replication archives & Base archive \nolinkurl{RARE_IST_R1_Replication_Package_20261204.zip} (SHA-256: \texttt{e89a5d7c28f65229\allowbreak d063289d28017b67\allowbreak 4f13be70d74260c9\allowbreak d5ae956f909cea84}; 1.05~MB, 65 files), companion addendum \nolinkurl{RARE_IST_R1_Addendum_20261205.zip} (SHA-256: \texttt{79ef028f11b187c3\allowbreak d2c444b4fc99b769\allowbreak 96cb422f40766c84\allowbreak 945e5610b9da9d6f}; 0.71~MB, 30 files), and outcome archive \nolinkurl{RARE_R1_outcome_data.zip} (Fig.~7 and Table~S16), archived under \url{https://github.com/frederesa7-boop/rare}. Raw datasets and third-party detector code must be obtained from original providers. \\"
    new_s12_row = (
        r"Replication archives & Primary 30-epoch archive \nolinkurl{RARE_IST_R1_30ep_Primary_20261206.zip} "
        f"(SHA-256: \\texttt{{{SHA_30EP}}}; {_primary['bytes'] / 2**20:.2f}~MB, {_primary['files']} files), outcome archive \\nolinkurl{{RARE_R1_outcome_data.zip}} "
        f"(SHA-256: \\texttt{{{SHA_OUT_SHORT}}}, Fig.~7 and Table~S16), plus base compact-budget archive "
        r"\nolinkurl{RARE_IST_R1_Replication_Package_20261204.zip} (\texttt{e89a5d7c...909cea84}) and addendum \nolinkurl{RARE_IST_R1_Addendum_20261205.zip} (\texttt{79ef028f...b9da9d6f}), archived under \url{https://github.com/frederesa7-boop/rare}. Raw datasets and third-party detector code must be obtained from original providers. \\"
    )
    assert old_s12_row in txt, "Missing Table S12 archive row"
    txt = txt.replace(old_s12_row, new_s12_row, 1)

    old_s12_note = r"\textbf{Reproducibility and audit boundary.} Running \texttt{python -B -X utf8 scripts/run\_all.py --out-dir ./reproduced\_outputs} inside the unzipped base archive verifies input hashes and recomputes Main Tables~3, 4, 6, Supplementary Tables~S1--S4, S6--S7, S8 (Panels~A, C), S9, S10 (Panel~A), S13, and all archived base CSVs from low-level frozen curves (re-aggregating Main Table~5, Table~S5, and archived Kendall CSVs; max deviation $9.44\times 10^{-16}$). Running \texttt{python -B -X utf8 scripts/verify\_addendum.py} inside the unzipped addendum verifies internal SHA-256 digests and all displayed summary statistics and intervals in Table~S2 Panel~C, Table~S8 Panel~B, Table~S10 Panel~B, Table~S13 decomposition, Section~7.4 power/inference audits, Table~S14, Table~S15 (plus archived window/fold sweeps), and the archived three-system external check directly from bundled summary CSVs rather than rerunning raw-telemetry training."
    new_s12_note = r"\textbf{Reproducibility and audit boundary.} Running \texttt{python -B -X utf8 verify\_30ep\_primary.py} inside \nolinkurl{RARE_IST_R1_30ep_Primary_20261206.zip} checks 25 internal SHA-256 digests, all six SWaT Table~S10A rows and all 352 cells of the 30-epoch 16-cost grid (max deviation $1.42\times 10^{-16}$) alongside the Table~S1, Table~5, and Experiment~E CSVs; \texttt{companion\_outcomes.py} inside \nolinkurl{RARE_R1_outcome_data.zip} regenerates Figure~7 and all numerical entries of Table~S16. The companion base archive (\texttt{scripts/run\_all.py}, max dev.\ $9.44\times 10^{-16}$) and addendum (\texttt{scripts/verify\_addendum.py}) preserve the ten-rule ablation (Table~6, S6), RE1-OB factorial (Table~S8), deduplication sweep (Table~S15), compact 1--2~ep sensitivity (Table~S14), and archived three-system check directly from frozen summary outputs rather than rerunning raw-telemetry training."
    assert old_s12_note in txt, "Missing Table S12 note"
    txt = txt.replace(old_s12_note, new_s12_note, 1)

    # 7. Update Section 8 Reproducibility Locator cleanly
    sec8_start = txt.index(r"\section{Reproducibility Locator for Archived Secondary Matrices}")
    new_sec8 = (
        r"\section{Reproducibility Locator for Archived Secondary Matrices}" + "\n"
        r"\label{sec:s8_locator}" + "\n\n"
        r"{\footnotesize Secondary full matrices (retaining all participating methods and wins/losses without omission) are archived as clean-room verified CSVs across four standalone archives: "
        f"\\textbf{{30ep ZIP}} = \\nolinkurl{{RARE_IST_R1_30ep_Primary_20261206.zip}} (SHA-256 \\texttt{{{SHA_30EP_SHORT}}}), "
        f"\\textbf{{Outcome ZIP}} = \\nolinkurl{{RARE_R1_outcome_data.zip}} (SHA-256 \\texttt{{{SHA_OUT_SHORT}}}, Fig.~7 and Table~S16), "
        r"\textbf{Base ZIP} = \nolinkurl{RARE_IST_R1_Replication_Package_20261204.zip} (\texttt{e89a5d7c...909cea84}; 10-rule, WADI, compact 1--2~ep baseline), and "
        r"\textbf{Addendum ZIP} = \nolinkurl{RARE_IST_R1_Addendum_20261205.zip} (\texttt{79ef028f...b9da9d6f}; RE1-OB factorial, dedup sweep, 3-system check, 30-epoch fit ledger; in \texttt{verify\_addendum.py}, SWaT dual-cost and 3-system labels retain pre-compaction names \texttt{Table~S10 Panel~C} and \texttt{Table~S16}).}\par" + "\n\n"
        r"\vspace{1pt}" + "\n"
        r"{\fontsize{6.3pt}{7.2pt}\selectfont%" + "\n"
        r"\setlength{\tabcolsep}{2.1pt}%" + "\n"
        r"\renewcommand{\arraystretch}{0.86}%" + "\n"
        r"\noindent\begin{tabularx}{\linewidth}{@{}P{0.22\linewidth}P{0.08\linewidth}P{0.31\linewidth}Y@{}}" + "\n"
        r"\toprule" + "\n"
        r"Archived matrix / analysis & Archive & Internal ZIP path & Exact filter predicate \& scope \\" + "\n"
        r"\midrule" + "\n"
        r"30-epoch paired Wilcoxon \& Holm blocks (all 8 $\mu$ values) & 30ep ZIP & \texttt{data/stats\_pairs\_30ep.csv} & \texttt{protocol in \{'leave\_one\_family', 'own\_envelope'\}} across all 8 $\mu\in[0,1]$ and 8 external baselines \\" + "\n"
        r"30-epoch own-envelope \& $\mu=0$ per-family and stratum matrices & 30ep ZIP & \texttt{data/revised\_per\_family\_\allowbreak matrix\_30ep.csv}; \texttt{revised\_stratifications\_30ep.csv} & \texttt{protocol in \{'leave\_one\_family', 'own\_envelope'\}}, \texttt{mu in \{0, 0.3, 0.5, 1\}}, all 11 policies and 4 strata \\" + "\n"
        r"30-epoch reliability matrices \& full 10-metric Kendall $\tau_b$ & 30ep ZIP & \texttt{data/revised\_general\_metrics\_\allowbreak macro\_30ep.csv}; \texttt{...\_kendall\_30ep.csv} & All 12 policies across \texttt{leave\_one\_family}, \texttt{own\_envelope}, and \texttt{fixed\_alpha\_0.0525}; raw \& oriented $\tau_b$ \\" + "\n"
        r"30-epoch 16-cost dual-industrial \& SWaT 7-view matrices & 30ep ZIP & \texttt{data/TRANSFER\_SUMMARY\_30ep.csv}; \texttt{swat\_dual\_cost\_30ep.csv} & All 16 $(\lambda,\mu)$ WADI+SWaT vs.\ 8-source transfers; all 7 SWaT views \& 3 groupings at $\mu=0.5$ \\" + "\n"
        r"Zero-overlap software screening (Exathlon \& Murphy) & 30ep ZIP & \texttt{data/exp\_e\_screening/\allowbreak SCREENING\_TABLE\_E.csv}; \texttt{PROTOCOL\_E\_TERMINATION\_SEAL.json} & Pre-scoring screening audit ($N_{\mathrm{new\_pub}}=0$: Exathlon lacks entity labels; all 68 Murphy runs inject at 10~s, 0 pure-normal runs) \\" + "\n"
        r"WADI six-run integer firing audit \& joint rule selection & Base ZIP & \texttt{data/frozen\_curves/wadi\_local\_6run\_\allowbreak integer\_audit.csv}; \texttt{reference\_targets/\allowbreak JOINT\_SUMMARY.csv} & \texttt{panel=='COMMON\_VALID'} ($\alpha\in\{0.03396, 0.05251\}$, 3 seeds); 16-cost source-side joint rule selection (0W/6T/8L) \\" + "\n"
        r"Multi-window deduplication sweep \& matched-burden LOFO folds & Addendum ZIP & \texttt{data/dedup\_control/window\_sensitivity\_\allowbreak table.csv}; \texttt{matched\_burden\_lofo\_folds.csv} & \texttt{window\_s in \{0, 60, 300, 900\}} across all 5 strata; all 7 matched-burden folds (\texttt{matched==False}) \\" + "\n"
        r"Archived 3-system external check \& DejaVu-B CI & Addendum ZIP & \texttt{data/exp\_b\_inference/\allowbreak external\_primary\_confirmatory\_summary.csv}; \texttt{...\_per\_system\_pairs.csv}; \texttt{...\_dejavu\_b\_153\_ci.csv} & Prespecified 3-system check (\texttt{PRIMARY\_N\_SYS\_3\_SW6}: Full $-0.0465$ vs.\ CUSUM $-0.0701$, $\Delta=+0.0236$, $p=0.75$, $n=3$; both $<0$ vs.\ Always-Hold) and DejaVu-B 153-incident CI \\" + "\n"
        r"30-epoch step/event curves \& full 16-cost strict Top-1 grid & Outcome ZIP & \texttt{revised\_companion\_event\_curves.csv}; \texttt{revised\_top1\_operating\_curves.csv}; \texttt{strict\_top1\_grid.csv} & 3,672 frozen 30-epoch operating points (column-index tie-breaking) and full 16-cost $\times$ 9-method $\times$ 2-protocol strict Top-1 matrix plus paired Wilcoxon table \\" + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabularx}\par}" + "\n\n"
        r"\end{document}" + "\n"
    )
    txt = txt[:sec8_start] + new_sec8
    SUPP.write_text(txt, encoding="utf-8")
    print("[PASS] Successfully updated supplement_r1.tex!")


if __name__ == "__main__":
    main()
