# Experiment-to-Code Map (RARE IST R1 — Main Manuscript & Supplementary Material)

Every active experiment in the final **30-epoch Major Revision R1** manuscript and supplementary material is registered in [`configs/experiments.json`](configs/experiments.json) and mapped 1-to-1 below. Obsolete pre-R1 exploratory scripts (`r26..r81`, `codex_round17..20`) have been removed.

## Part A: Main Manuscript Suite (`scripts/reproduce_main.py`)

| Node ID | Paper Section | Targets | Executable Module | Archive Input(s) | Verification Level |
| --- | --- | --- | --- | --- | --- |
| `main_01_primary_cost_grid` | Sec. 6.1–6.2 | **Table 3, Table 4, Figs. 3–5** | [`experiments/main/exp01_primary_cost_grid.py`](experiments/main/exp01_primary_cost_grid.py) | `RARE_IST_R1_30ep_Primary_20261206.zip` | Tier 1 (Full 352-cell recompute, `< 2e-16`) |
| `main_02_display_reliability` | Sec. 6.3 | **Table 5, Fig. 6(a)** | [`experiments/main/exp02_display_reliability.py`](experiments/main/exp02_display_reliability.py) | `RARE_IST_R1_30ep_Primary_20261206.zip` | Tier 2 (Macro re-aggregation from family metrics) |
| `main_03_branch_ablation` | Sec. 6.4 | **Table 6, Fig. 8** | [`experiments/main/exp03_branch_ablation.py`](experiments/main/exp03_branch_ablation.py) | `RARE_IST_R1_Replication_Package_20261204.zip` | Tier 1 (Full 10-rule recompute at $\mu=0.5$) |
| `main_04_companion_outcomes` | Sec. 6.3 | **Fig. 7** (& Table S16) | [`experiments/main/exp04_companion_outcomes.py`](experiments/main/exp04_companion_outcomes.py) | `RARE_R1_outcome_data.zip` | Tier 1 (Standalone curve verify & plot build) |
| `main_05_runtime_benchmark` | Sec. 5, 6.5 | **Table 2, Fig. 9** (& Table S12) | [`experiments/main/exp05_runtime_benchmark.py`](experiments/main/exp05_runtime_benchmark.py) | `configs/protocol_freeze.json` | Tier 3 (102,342-param & CPU timing check) |

> **Conceptual / Provenance items:** Figure 1 (`Figure_01_exposure_protocol.pdf`) and Figure 2 (`Figure_02_reference_agreement.pdf`) are vector schematics; Table 1 (`tab:ranker_scope`) provenance counts are verified inside `supp_04_transfer_and_swat_exporters`.

---

## Part B: Supplementary Material Suite (`scripts/reproduce_supplement.py`)

| Node ID | Supp. Section | Targets | Executable Module | Archive Input(s) | Verification Level |
| --- | --- | --- | --- | --- | --- |
| `supp_01_paired_inference_and_sensitivity` | Supp. Sec. 1–3 | **Tables S1–S5, S7** | [`experiments/supplement/supp01_paired_inference_and_sensitivity.py`](experiments/supplement/supp01_paired_inference_and_sensitivity.py) | `RARE_IST_R1_30ep_Primary_20261206.zip` | Tier 1 / Tier 2 verified |
| `supp_02_ablation_and_wadi_audit` | Supp. Sec. 2 | **Table S6** (Panels A–C) | [`experiments/supplement/supp02_ablation_and_wadi_audit.py`](experiments/supplement/supp02_ablation_and_wadi_audit.py) | `RARE_IST_R1_Replication_Package_20261204.zip` | Tier 1 (10-rule $\mu\in\{0,1\}$ + WADI 6-run audit) |
| `supp_03_re1ob_calibration_factorial` | Supp. Sec. 3 | **Table S8, Fig. 6(b)** | [`experiments/supplement/supp03_re1ob_calibration_factorial.py`](experiments/supplement/supp03_re1ob_calibration_factorial.py) | Base ZIP + Addendum ZIP | Tier 1 (3-arm control + $2\times 2\times 2$ factorial) |
| `supp_04_transfer_and_swat_exporters` | Supp. Sec. 4–6 | **Table 1, Tables S9–S11, S13** | [`experiments/supplement/supp04_transfer_and_swat_exporters.py`](experiments/supplement/supp04_transfer_and_swat_exporters.py) | 30ep ZIP + Base ZIP + Addendum ZIP | Tier 1 / Tier 2 verified |
| `supp_05_neural_budget_30ep` | Supp. Sec. 6 | **Table S14** | [`experiments/supplement/supp05_neural_budget_30ep.py`](experiments/supplement/supp05_neural_budget_30ep.py) | `RARE_IST_R1_Addendum_20261205.zip` | Tier 1 (50 pools / 150/150 PASS ledger) |
| `supp_06_dedup_external_and_screening` | Sec. 6.2, 7.4; Supp. Sec. 7–8 | **Table S15**, Power/MDE, 3-System Check, Screening | [`experiments/supplement/supp06_dedup_external_and_screening.py`](experiments/supplement/supp06_dedup_external_and_screening.py) | Addendum ZIP + 30ep ZIP | Tier 1 / Tier 2 verified |

---

## Part C: Core First-Party Library & Pipeline Modules

- **RARE Exposure & Historical Context Library (`src/rare/`):**
  - `memory.py` — Causal multiscale memory bank (7 geometric scales `64..16,384`, 10-feature tokens, trailing 1,024 anchor).
  - `encoder.py` & `training.py` — 102,342-parameter `HistoricalContextMQEncoder` (`PACEV2Envelope(..., route="MQ")`), multi-quantile pinball loss `(0.90, 0.95, 0.99)`, strictly causal chunked inference.
  - `gates.py` — Past-only scalar gates (`FixedQuantileGate`, `RollingQuantileGate`, `CusumGate`, `AdaptiveConformalGate`, `split_conformal_actions`, `sprt_actions`).
  - `agreement.py` — RARE 2-of-3 quorum and all 10 Boolean vote rules, `median + 8 IQR` calibration trimming.
  - `metrics.py` — Two-Cost NDU, LOFO & own-envelope selection, display precision, in-range matched-FPR interpolation, exact $2^n$ Wilcoxon signed-rank, and Holm-Bonferroni adjustment.
- **Upstream Ranker Contracts (`src/rca/`):** Label-separated `EvidenceStream`/`FrozenReplay` schema, BARO/nSigma statistical kernels, CrGSTA alignment adapter.
- **External Detector Specs (`src/baselines/`):** Score-import contracts & metadata only (`d3r.py` marks `redistributable=False`).
- **30-Epoch Table & Figure Builders (`experiments/pipeline_30ep/`):** Exact scripts (`01..06_30ep.py`, `build_manuscript_figures.py`, `companion_outcomes.py`) that built the final R1 tables, figures, and archives.
