# Third-Party Data & Code Redistribution Scope and Local Rebuild Guide

This document audits the redistribution status of every benchmark dataset,
upstream RCA ranker, external baseline implementation, and derived artifact
associated with the RARE Major Revision R1 manuscript (`INFSOF-D-26-01972`).

---

## 1. What Is Distributed in This Repository (Redistributable)

Only **first-party code (Apache-2.0)**, **sanitized protocol configurations**,
**cryptographic provenance manifests**, **LaTeX manuscript sources/PDFs**, and
**four standalone aggregate-curve replication archives** (`replication_archives/`)
are distributed:

1. **Primary 30-epoch archive (`RARE_IST_R1_30ep_Primary_20261206.zip`, SHA-256 `ca64a210...34373e8f`):**
   - 9-family × 11-policy × seed × 24-level $\alpha$ aggregate `(JDR, FPR, WFR)` curves under 30-epoch early-stopping neural baselines (`TranAD`, `MTGFlow`, `D3R`; 150/150 fits across 50 FIT pools).
   - Recomputed 352-cell cost grid, exact $2^9$ Wilcoxon + Holm tables, 61-price sweeps, dual-industrial transfers, software-only folds, matched-FPR tables, SWaT 7-exporter dual-cost & Panel A seed curves, and the Exathlon/Murphy pre-scoring screening seal.
2. **Companion outcome archive (`RARE_R1_outcome_data.zip`, SHA-256 `578bc5c2...69fd8a2c`):**
   - Frozen 3,672-row 30-epoch step/event-horizon and strict Top-1 operating curves plus `companion_outcomes.py` regenerating **Figure 7** and **Table S16**.
3. **Base compact-budget archive (`RARE_IST_R1_Replication_Package_20261204.zip`, SHA-256 `e89a5d7c...909cea84`):**
   - Ten-rule branch ablation curves (Table 6 & Table S6), WADI 6-run integer audit totals, RE1-OB 3-arm calibration control curves (Table S8 Panel A), source-aligned sensitivity curves (Table S13), and compact 1–2 epoch baseline reference curves.
4. **Addendum archive (`RARE_IST_R1_Addendum_20261205.zip`, SHA-256 `79ef028f...b9da9d6f`):**
   - RE1-OB matched-budget $2\times 2\times 2$ FIT×CAL factorial (Table S8 Panel B), 50-pool 30-epoch training ledger (Table S14), 5-minute ordered Top-3 deduplication sweep (Table S15), inference/power tables, and archived 3-system external software check.

**Zero raw telemetry rows, zero timestamps, zero sensor/metric matrices, zero
step-by-step action stores, and zero trained neural checkpoints are included.**

---

## 2. Third-Party Benchmark Datasets (External — Obtain from Original Providers)

Users wishing to rebuild end-to-end replay trajectories from raw telemetry must
obtain each dataset independently under its original provider terms:

| Family | Domain | Official Source | Access / Redistribution Restriction | Included Here? |
| --- | --- | --- | --- | --- |
| **SWaT** | Industrial control (ICS) | iTrust, SUTD: https://www.sutd.edu.sg/itrust/itrust-labs/datasets/ | **Restricted:** Request required from iTrust; redistribution of raw data and per-timestep telemetry derivatives is prohibited by iTrust terms of usage. | Aggregate 24-$\alpha$ curves only |
| **WADI** | Industrial control (ICS) | iTrust, SUTD: https://www.sutd.edu.sg/itrust/itrust-labs/datasets/ | **Restricted:** Request required from iTrust; redistribution prohibited by iTrust terms of usage. | Aggregate 24-$\alpha$ curves & 12-row integer audit totals only |
| **RCAEval** | Microservices (7 subsets incl. RE1-OB) | Zenodo: https://doi.org/10.5281/zenodo.14590730 | Public research archive; multi-GB raw telemetry excluded | Aggregate curves only |
| **Eadro** | Microservices (SN) | Zenodo: https://doi.org/10.5281/zenodo.7615394 | Public research archive; raw telemetry excluded | Aggregate curves only |
| **GAIA** | Online services | CloudWise GitHub: https://github.com/CloudWise-OpenSource/GAIA-DataSet | Public repository; raw telemetry excluded | Aggregate curves only |
| **DejaVu** | Online services (A1/A2/C) | Zenodo: https://doi.org/10.5281/zenodo.6955909 | Public research archive; raw telemetry excluded | Aggregate curves only |
| **PetShop** | Online services | Amazon Science GitHub: https://github.com/amazon-science/petshop-root-cause-analysis | Apache-2.0 code / CC-BY-4.0 dataset; raw telemetry excluded | Aggregate curves only |
| **Nezha** | Microservices (OB/TT) | GitHub: https://github.com/IntelligentDDS/Nezha | Public research repository; raw telemetry excluded | Aggregate curves only |
| **LEMMA-RCA** | Hybrid IT/OT | Project page: https://lemma-rca.github.io/ | Public dataset links; raw telemetry excluded | Aggregate curves only |

---

## 3. Third-Party Upstream Implementations (External — Not Vendored)

Consistent with [`third_party/versions.lock.json`](../third_party/versions.lock.json),
no third-party detector or ranker source trees are vendored in this repository:

| Project | Role | Pinned Commit | License | Redistribution Policy |
| --- | --- | --- | --- | --- |
| **AERCA** | SWaT upstream ranker | `c3dd49d88568d77c3e1ecb9a40472cd77a79b930` | MIT | External checkout only (`third_party/fetch.py`) |
| **TranAD** | Telemetry detector baseline | `7ffb98d0c18189cc3d9ab732b4cb0278200a0af0` | BSD-3-Clause | External checkout only (`third_party/fetch.py`) |
| **MTGFlow** | Telemetry detector baseline | `f8cb9ea225fd7e64cfb4556dae3525accac285f5` | MIT | External checkout only (`third_party/fetch.py`) |
| **D3R** | Telemetry detector baseline | `9a812ce92452f4e685e0f468fd4b54b051aef2b7` | **Undeclared in snapshot** | **External-only** (never distributed; explicit license-review flag required in `fetch.py`) |
| **PetShop RCA** | Reference dataset & adapter | `2e96f937c4c044b8b4aad03217592cd52e66db5d` | Apache-2.0 / CC-BY-4.0 | External checkout only (`third_party/fetch.py`) |

---

## 4. Local End-to-End Rebuild & CPU Runtime Benchmark

1. **Clean-room table & figure verification (no raw data required):**
   ```bash
   python -B -X utf8 scripts/verify_all_archives.py
   ```
2. **CPU latency & memory microbenchmark (Table 2 / Figure 9 / Table S12 methodology):**
   Install PyTorch (`pip install torch`) and run single-threaded timing (`128` warmup steps, `5` repetitions across `C in {16, 64, 256}` channels) on the frozen `102,342`-parameter `HistoricalContextMQEncoder` and `512`-step `RollingQuantileGate`:
   ```bash
   python -B -X utf8 scripts/benchmark_runtime.py
   ```
3. **Full raw-telemetry replay (optional, requires external datasets & checkouts):**
   - Obtain the 7 public benchmark archives and request SWaT & WADI from iTrust (SUTD).
   - Fetch pinned upstream baselines locally via `third_party/fetch.py` after reviewing each upstream license.
   - Follow the physical FIT/CAL/TEST boundaries documented in Manuscript Table 1 and Supplementary Table S11, freeze each 24-level action grid before label joining (`src/rca/evidence_schema.py`, `src/rare/agreement.py`), and cross-check the resulting curves against `replication_archives/RARE_IST_R1_30ep_Primary_20261206.zip`.
