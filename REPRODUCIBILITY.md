# Reproducibility Contract (RARE IST R1 — 30-Epoch Primary)

This repository consolidates the first-party RARE implementation, the structured Main Manuscript + Supplementary Material verification suites (`configs/experiments.json`), all four frozen standalone clean-room replication archives (`replication_archives/`), and the clean compilable LaTeX sources (`paper/`).

Legacy pre-revision exploratory scripts and superseded one-cost artifacts from the initial submission snapshot (`19d43f08` / `bfcd9da8`) have been removed from the active tree while preserving git history on `main`.

## Capability Boundary

1. **Tier 1 — Full Recompute from Frozen Curves (offline, included):**
   - `main_01_primary_cost_grid` (Table 3, Table 4, Figs. 3–5): recomputes all **352 cells** of the 16-cost macro grid (`own_envelope` & `LOFO`) directly from `primary_9family_11method_curves_30ep.csv` (max deviation `1.42e-16`).
   - `main_03_branch_ablation` & `supp_02_ablation_and_wadi_audit` (Table 6, Table S6, Fig. 8): recompute all **10 Boolean vote rules** directly from `ablation_10rule_9family_curves.csv` (max deviation `< 1e-14`).
   - `main_04_companion_outcomes` (Fig. 7, Table S16): regenerates step/event-horizon and strict Top-1 curves directly from `RARE_R1_outcome_data.zip`.
   - `supp_01`, `supp_03`, `supp_04`, `supp_05`, `supp_06`: verify all supplementary tables (`S1–S15`), RE1-OB $2\times 2\times 2$ factorial, SWaT 7-exporter dual-cost & Panel A seed curves, 50-pool 30-epoch fit ledger (`150/150 PASS`), 5-minute deduplication sweep, power/MDE, 3-system external check, and Exathlon/Murphy screening.
2. **Tier 2 — Macro Re-Aggregation & Verified Compact Summaries (offline, included):**
   - `main_02_display_reliability` (Table 5, Fig. 6a) and `supp_01` (Table S5, Kendall $\tau_b$): re-aggregate family-level operating-point general metrics; reconstructing raw step-level trajectories/event delays requires external datasets.
3. **Tier 3 — Hardware Benchmark & Raw-to-Curve End-to-End Replay (external datasets required):**
   - `main_05_runtime_benchmark` & `scripts/benchmark_runtime.py` verify the `102,342`-parameter Historical Context MQ encoder and reproduce single-threaded CPU timing methodology on synthetic streams.
   - Raw benchmark telemetry (notably access-restricted **iTrust SWaT/WADI**), checkpoints, and third-party detectors (**D3R** undeclared license) are never redistributed; see [DATA.md](DATA.md).

## Navigation

- [EXPERIMENT_TO_CODE.md](EXPERIMENT_TO_CODE.md) — Complete claim/table/figure-to-code map (Main + Supplement).
- [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) — Suite architecture and archive coverage.
- [docs/TABLE_AND_FIGURE_REPRODUCIBILITY_INDEX.md](docs/TABLE_AND_FIGURE_REPRODUCIBILITY_INDEX.md) — Exact cell-level locator for Main Tables 1–6, Figs. 1–9, Supp. Tables S1–S16, and Fig. S1.
- [docs/REPRODUCTION.md](docs/REPRODUCTION.md) — Step-by-step verification and LaTeX build guide.
