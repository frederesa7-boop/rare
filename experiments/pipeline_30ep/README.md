# 30-Epoch Paper Generation Pipeline (Reference Scripts)

This directory archives the exact first-party analysis, table-generation, and
figure-generation scripts that produced the final 30-epoch R1 manuscript tables,
figures, and standalone archives from the frozen 30-epoch curve and step-outcome
products:

| Script | Role |
| --- | --- |
| `01_curves_and_macro_30ep.py` | Recomputes the 9-family × 11-policy 30-epoch macro utility grid (352 cells), exact $2^9$ Wilcoxon + Holm-Bonferroni tables, 61-price sweeps, dual-industrial transfers, software-only transfer folds, matched-FPR tables, and SWaT 7-view summaries. |
| `02_step_metrics_and_outcomes_30ep.py` | Recomputes operating-point display reliability (`Table 5`, `Table S5`), Kendall $\tau_b$, step/event-horizon operating curves, and strict Top-1 companion metrics. |
| `03_build_30ep_figures.py` | Regenerates Figures 3–6 and Figure 8 (`Figure_03_operating_geometry_and_cost.pdf`, `Figure_04_paired_and_heldout.pdf`, `Figure_04_family_heterogeneity.pdf`, `Figure_06_reliability_calibration.pdf`, `Figure_05_ablation_local.pdf`). |
| `04_generate_30ep_latex_tables.py` | Generates the LaTeX fragments (`table2_main_results.tex`, `table3_revised_families.tex`, `table4_reliability_general.tex`, `table5_ablation.tex`) and supplementary 30-epoch tables. |
| `05_build_and_verify_30ep_archives.py` | Packages `RARE_IST_R1_30ep_Primary_20261206.zip` and `RARE_R1_outcome_data.zip` with internal `SHA256SUMS.txt` manifests. |
| `06_splice_supplement_30ep.py` | Updates `supplement_r1.tex` with the regenerated 30-epoch tables while preserving all frozen non-neural controls. |
| `build_manuscript_figures.py` | Publication-style Matplotlib rendering helpers shared across manuscript figures. |
| `companion_outcomes.py` | Standalone generator for Figure 7 (`Figure_07_outcome_horizons.pdf`) and Table S16 (`table_s16_companion_outcomes.tex`), also bundled inside `replication_archives/RARE_R1_outcome_data.zip`. |

## Standalone Clean-Room Reproduction

To verify all published numerical tables and figures **without** reconstructing
raw telemetry or workspace directories, run from the repository root:

```bash
python -B -X utf8 scripts/verify_all_archives.py
```

Running `01_curves_and_macro_30ep.py` or `02_step_metrics_and_outcomes_30ep.py`
from raw neural checkpoints additionally requires obtaining the external
benchmark datasets documented in `docs/DATA_AND_THIRD_PARTY_SCOPE.md`.
