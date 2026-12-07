# Complete Table-by-Table and Figure-by-Figure Reproducibility Index (RARE IST R1, 30-Epoch Primary)

This index maps **every table (Main Tables 1–6, Supplementary Tables S1–S16)** and **every figure (Main Figures 1–9, Supplementary Figure S1)** in the final compiled R1 PDFs (`paper/pdf/RARE_R1_working_manuscript.pdf` and `paper/pdf/RARE_R1_supplement.pdf`) to the four exact standalone archives in [`replication_archives/`](../replication_archives/):

- **30ep ZIP:** `RARE_IST_R1_30ep_Primary_20261206.zip` (`ca64a2107b1b1d643d18b4e72d45acabe992cf8610d91d379f850eaf34373e8f`)
- **Outcome ZIP:** `RARE_R1_outcome_data.zip` (`578bc5c2cff994ce3320f269dbfa88149273b1fe3f4a9de4fc604aaa69fd8a2c`)
- **Base ZIP:** `RARE_IST_R1_Replication_Package_20261204.zip` (`e89a5d7c28f65229d063289d28017b674f13be70d74260c9d5ae956f909cea84`)
- **Addendum ZIP:** `RARE_IST_R1_Addendum_20261205.zip` (`79ef028f11b187c3d2c444b4fc99b76996cb422f40766c84945e5610b9da9d6f`)

### Reproducibility Tiers
- **Tier 1 (Full Recompute from Frozen Curves):** Recomputed directly from distributable `family × method × seed × 24 α` `(JDR, FPR_N, WFR)` curves or signed RE1-OB arm curves and verified cell-by-cell (`<= 1e-15` float tolerance).
- **Tier 2 (Macro Re-Aggregation / Verified Compact Summary):** Macro aggregation, rank correlation, or curve plotting verified from compact operating-point or aggregate count tables; regenerating raw step-level trajectories requires external benchmark datasets.
- **Tier 3 (Conceptual / Provenance / Hardware Benchmark):** Schematic diagram, protocol ledger, or single-threaded CPU timing benchmark (`scripts/benchmark_runtime.py`).

---

## Part A: Main Manuscript Tables (Tables 1–6)

| Table | LaTeX Label & File | Tier | Primary Archive & Internal Path(s) | Verification Entrypoint |
| --- | --- | --- | --- | --- |
| **Table 1** | `tab:ranker_scope` (`table_ranker_scope.tex`) | Tier 3 (Provenance) | Addendum ZIP `data/stratum_and_swat/task4_nine_family_ungated_hits_audit.csv`; Base ZIP `MANUSCRIPT_SNAPSHOT_MANIFEST.csv` | `verify_addendum.py` |
| **Table 2** | `tab:operational_profile` (`main_operational_profile.tex`) | Tier 3 (Config + CPU) | `configs/protocol_freeze.json`; `scripts/benchmark_runtime.py` (`102,342` params) | `tests/test_rare_core.py`, `scripts/benchmark_runtime.py` |
| **Table 3** | `tab:main_results` (`table2_main_results.tex`) | **Tier 1 (Full Recompute)** | **30ep ZIP** `data/primary_9family_11method_curves_30ep.csv` → `data/FAULT_COST_GRID_30ep.csv` (352 cells) | `verify_30ep_primary.py` (max dev. `1.42e-16`) |
| **Table 4** | `tab:revised_families` (`table3_revised_families.tex`) | **Tier 1 (Full Recompute)** | **30ep ZIP** `data/primary_9family_11method_curves_30ep.csv` → `data/revised_per_family_matrix_30ep.csv`, `data/revised_stratifications_30ep.csv` | `verify_30ep_primary.py` |
| **Table 5** | `tab:reliability_general` (`table4_reliability_general.tex`) | Tier 2 (Macro Re-Agg.) | **30ep ZIP** `data/revised_general_metrics_family_30ep.csv` → `data/revised_general_metrics_macro_30ep.csv` | `verify_30ep_primary.py` |
| **Table 6** | `tab:ablation_10rule` (`table5_ablation.tex`) | **Tier 1 (Full Recompute)** | **Base ZIP** `data/frozen_curves/ablation_10rule_9family_curves.csv` → `revised_10rule_ablation.csv`, `revised_ablation_decomposition.csv` | `scripts/run_all.py` (exact verbatim match; non-neural branches unchanged by 30ep) |

---

## Part B: Main Manuscript Figures (Figures 1–9)

> **Filename note:** Internal PDF filenames reflect historical drafting order (e.g., compiled **Figure 5** is `Figure_04_family_heterogeneity.pdf`, compiled **Figure 8** is `Figure_05_ablation_local.pdf`, compiled **Figure 9** is `Figure_07_runtime_scaling.pdf`). Both compiled figure numbers and exact filenames under `paper/manuscript/` are listed below.

| Compiled Figure | LaTeX Label & PDF Filename | Tier | Primary Archive & Script |
| --- | --- | --- | --- |
| **Figure 1** | `fig:problem` (`Figure_01_exposure_protocol.pdf`) | Tier 3 (Conceptual) | Vector schematic of the online Fire/Hold exposure protocol |
| **Figure 2** | `fig:arch` (`Figure_02_reference_agreement.pdf`) | Tier 3 (Architecture) | Vector schematic of RARE's 3-branch temporal reference agreement |
| **Figure 3** | `fig:cost_sensitivity` (`Figure_03_operating_geometry_and_cost.pdf`) | **Tier 1** | **30ep ZIP** (`primary_9family_11method_curves_30ep.csv`, `grid_scores_30ep.csv`) + `experiments/pipeline_30ep/03_build_30ep_figures.py` |
| **Figure 4** | `fig:paired_and_heldout` (`Figure_04_paired_and_heldout.pdf`) | **Tier 1** | **30ep ZIP** (`stats_pairs_30ep.csv`, `TRANSFER_SUMMARY_30ep.csv`, `software5_folds_30ep.csv`) + `03_build_30ep_figures.py` |
| **Figure 5** | `fig:family_heterogeneity` (`Figure_04_family_heterogeneity.pdf`) | **Tier 1** | **30ep ZIP** (`revised_per_family_matrix_30ep.csv`, `FAULT_COST_GRID_30ep.csv`) + `03_build_30ep_figures.py` |
| **Figure 6** | `fig:reliability_calibration` (`Figure_06_reliability_calibration.pdf`) | Panel (a) Tier 2 / Panel (b) Tier 1 | Panel (a): **30ep ZIP** `revised_general_metrics_macro_30ep.csv`; Panel (b): **Base ZIP** `re1ob_calibration/*.csv` + `03_build_30ep_figures.py` |
| **Figure 7** | `fig:outcome_horizons` (`Figure_07_outcome_horizons.pdf`) | **Tier 1 (Standalone)** | **Outcome ZIP** (`revised_companion_event_curves.csv`, `revised_top1_operating_curves.csv`, `companion_outcomes.py`) |
| **Figure 8** | `fig:ablation_local` (`Figure_05_ablation_local.pdf`) | **Tier 1** | **Base ZIP** (`ablation_10rule_9family_curves.csv`, `FIXED_BRANCH.csv`) + `03_build_30ep_figures.py` |
| **Figure 9** | `fig:runtime` (`Figure_07_runtime_scaling.pdf`) | Tier 3 (Hardware) | Single-threaded CPU benchmark (`1.81 / 3.81 / 12.10 ms/step` at `C=16/64/256`; protocol in `scripts/benchmark_runtime.py`) |

---

## Part C: Supplementary Material (Tables S1–S16 & Figure S1)

| Supp. Item | Label in `supplement_r1.tex` | Tier | Primary Archive & Internal Path(s) |
| --- | --- | --- | --- |
| **Table S1** | `tab:s1_paired_stats` (Multiplicity-adjusted paired inference) | **Tier 1** | **30ep ZIP** `data/stats_pairs_30ep.csv`, `data/stats_summary_30ep.csv` |
| **Table S2** | `tab:s2_price_sensitivity` (61-price sweep, LOO omission, frozen $\mu=0$, 14-cost strata) | **Tier 1** | **30ep ZIP** `data/grid_scores_30ep.csv`, `data/table_s2_panelB_repriced_mu0_30ep.csv`, `data/table_s2_panelC_30ep.csv` |
| **Table S3** | `tab:s3_family_mu05` (Companion LOFO matrix at $\lambda=1, \mu=0.5$) | **Tier 1** | **30ep ZIP** `data/revised_per_family_matrix_30ep.csv` |
| **Table S4** | `tab:s4_stratifications` (Provenance & domain stratifications) | **Tier 1** | **30ep ZIP** `data/revised_stratifications_30ep.csv` |
| **Table S5** | `tab:s5_fixed_alpha_reliability` (Common level $\alpha=0.0525$ reliability) | Tier 2 | **30ep ZIP** `data/revised_general_metrics_macro_30ep.csv`, `data/revised_general_metrics_kendall_30ep.csv` |
| **Table S6** | `tab:s6_ablation_detail` (10-rule $\mu\in\{0,1\}$, fixed $\alpha$, WADI 6-run integer audit) | Panels A–B Tier 1 / Panel C Tier 2 | **Base ZIP** `ablation_10rule_9family_curves.csv`, `wadi_local_6run_integer_audit.csv`, `JOINT_SUMMARY.csv` |
| **Table S7** | `tab:s7_matched_fpr` (Matched realized FPR & nominal-vs-realized FPR) | **Tier 1** | **30ep ZIP** `data/revised_matched_fpr_macro_30ep.csv`, `data/revised_nominal_vs_realized_fpr_30ep.csv` |
| **Table S8** | `tab:s8_re1ob_calibration` (RE1-OB 3-arm control & matched-budget $2\times 2\times 2$ factorial) | **Tier 1** | **Base ZIP** `re1ob_calibration/*.csv`; **Addendum ZIP** `data/exp_a_calibration/*.csv` |
| **Table S9** | `tab:s9_transfer_scope` (WADI+SWaT dual-industrial transfer audit) | **Tier 1** | **30ep ZIP** `data/TRANSFER_SUMMARY_30ep.csv`, `data/TRANSFER_FOLDS_30ep.csv` |
| **Table S10** | `tab:s10_swat_rebuild` (SWaT 7-exporter comparison across all 7 rankers) | **Tier 1** | **30ep ZIP** `data/swat_panelA_seed_curves_30ep.csv`, `data/swat_panelA_and_0525_30ep.json`, `data/swat_dual_cost_30ep.csv` |
| **Table S11** | `tab:s11_provenance` (Physical FIT/CAL/TEST provenance & ungated Top-3 audit) | Tier 2/3 | **Addendum ZIP** `data/stratum_and_swat/task4_nine_family_ungated_hits_audit.csv`; **Base ZIP** `same_cost_original_and_revision.csv` |
| **Table S12** | `tab:s12_runtime` (Model profile, CPU scaling, software/hardware environment) | Tier 3 | `configs/protocol_freeze.json`; `scripts/benchmark_runtime.py` |
| **Table S13** | `tab:s13_software_transfer` (Mixed-domain vs software-only transfer) | **Tier 1** | **30ep ZIP** `data/software5_folds_30ep.csv`; **Base ZIP** `sensitivity_16_all5_replacement_curves.csv`; **Addendum ZIP** `s16_rare_vs_cusum_decomposition.csv` |
| **Table S14** | `tab:s14_neural_budget` (30-epoch early-stopping vs compact 1–2 ep comparison) | **Tier 1** | **Addendum ZIP** `data/neural_budget_30ep/*.csv`; **30ep ZIP** `data/FAULT_COST_GRID_30ep.csv` |
| **Table S15** | `tab:s15_dedup_control` (Post-hoc 5-minute Top-3 deduplication sensitivity) | Tier 2 | **Addendum ZIP** `data/dedup_control/*.csv` (`window_sensitivity_table.csv`, `matched_burden_lofo_folds.csv`) |
| **Table S16** | `tab:s16_companion_outcomes` (Step/event-horizon & strict Top-1 companion outcomes) | **Tier 1 (Standalone)** | **Outcome ZIP** (`revised_companion_event_curves.csv`, `revised_top1_operating_curves.csv`, `strict_top1_grid.csv`, `strict_top1_paired_comparisons.csv`, `companion_outcomes.py`) |
| **Figure S1** | `fig:s1_vote_trace` (`Figure_S01_gaia_vote_trace.pdf`) | Tier 2 (Case trace) | First three complete fault intervals of the GAIA July BARO replay (`paper/supplement/Figure_S01_gaia_vote_trace.pdf`) |
| **Sec. 8 Locator** | Exathlon & Murphy screening; archived 3-system external check; power/MDE | Tier 1/2 | **30ep ZIP** `data/exp_e_screening/*`; **Addendum ZIP** `data/exp_b_inference/*` |
