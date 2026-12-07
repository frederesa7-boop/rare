# RARE

**RARE: Reliability-aware ranking exposure for online root-cause analysis via temporal reference agreement**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)

Official code, structured experiment suite (**Main Manuscript + Supplementary Material**), clean-room replication archives, and LaTeX manuscript sources for Major Revision R1 (*Information and Software Technology*, Elsevier, 2026).

**Authors:** Mingyu Yuan, Ji Li, Lan Jin, and Chuanwen Li  
**Repository:** [frederesa7-boop/rare](https://github.com/frederesa7-boop/rare)

---

## Overview & Key Results (30-Epoch Primary R1 Release)

RARE wraps any fixed online RCA ranker that exports time-indexed candidate evidence and decides—strictly from past observations and without modifying the upstream ranking—whether to **Fire** (display the current Top-3) or **Hold**. At each step *t* and common nominal level α, RARE fires when **at least two of three past-only temporal references** agree: **Historical Context (*H*, 102,342-param causal multiscale MQ Transformer)**, **Global Anchor (*G*)**, and **Local Adaptive (*L*, 512-step rolling window)**.

Across nine benchmark replay families under 30-epoch early-stopping neural baselines (`TranAD`, `MTGFlow`, `D3R`; 150/150 fits across 50 FIT pools), `Domain-BOCPD`, and four past-only sequential gates (`CUSUM`, `ACI`, `Split-conformal`, `SPRT`), evaluated by **Two-Cost Net Diagnostic Utility** $U_k(\alpha;\lambda,\mu) = \mathrm{JDR}@k - \lambda\,\mathrm{FPR}_{\mathcal{N}} - \mu\,\mathrm{WFR}@k$:

- **Nine-family LOFO transfer (14 positive error-cost settings):** RARE exceeds all eight external baselines at **11/14** settings (**14/14** under within-family test-grid selection).
- **Primary costs ($\mu=0.5$):** LOFO margins over the closest external baseline are **$+0.0338$** ($\lambda=0.5$) and **$+0.0325$** ($\lambda=1.0$).
- **Fault-period display reliability:** Across the eight firing families, Top-3 display precision rises from **38.6%** ungated (**38.5%** across all nine) to **57.7%** ($\lambda=0.5$) and **58.3%** ($\lambda=1.0$), at nine-family normal firing rates of **7.5%** and **4.1%**.
- **Inference:** All nine-family Holm-adjusted paired Wilcoxon $p > 0.05$ (minimum $0.0625$ overall; at $\mu=0.5$, $0.625$ for LOFO and $0.125$ within families).

---

## Start with Offline Verification (Main + Supplement)

Install Python 3.11+ dependencies (`pip install -r requirements.txt`), then verify repository integrity and run the structured Main Manuscript and Supplementary Material suites directly against the bundled archives (no external dataset, GPU, or author workspace required):

```bash
# 1. Verify repository checksums, FILE_INVENTORY.csv, archive digests, and release hygiene
python -B -X utf8 scripts/verify_repository.py --json

# 2. Run Main Manuscript experiments (Tables 1-6, Figures 1-9)
python -B -X utf8 scripts/reproduce_main.py

# 3. Run Supplementary Material experiments (Tables S1-S16, Figure S1)
python -B -X utf8 scripts/reproduce_supplement.py

# 4. Run full suite + clean-room verification of all 4 standalone ZIP archives
python -B -X utf8 scripts/reproduce_all.py

# 5. Run unit & compliance tests
python -B -X utf8 -m unittest discover -s tests -v
```

See [QUICKSTART.md](QUICKSTART.md), [EXPERIMENT_TO_CODE.md](EXPERIMENT_TO_CODE.md), and [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for node-level flags (`--list`, `--only`, `--dry-run`, `--json`).

---

## Standalone Clean-Room Replication Archives

All four standalone archives cited in the manuscript and supplement are archived **byte-for-byte unmodified** under [`replication_archives/`](replication_archives/):

| Archive | Size | Files | SHA-256 | Scope |
| --- | ---: | ---: | --- | --- |
| [`RARE_IST_R1_30ep_Primary_20261206.zip`](replication_archives/RARE_IST_R1_30ep_Primary_20261206.zip) | 0.56 MB | 26 | `ca64a2107b1b1d643d18b4e72d45acabe992cf8610d91d379f850eaf34373e8f` | 30-epoch primary 9-family curves (352 cells, max dev. $1.42\times 10^{-16}$), SWaT 7-view rebuild (Table S10), Exathlon/Murphy screening |
| [`RARE_R1_outcome_data.zip`](replication_archives/RARE_R1_outcome_data.zip) | 0.17 MB | 7 | `578bc5c2cff994ce3320f269dbfa88149273b1fe3f4a9de4fc604aaa69fd8a2c` | Frozen 3,672-row 30-epoch step/event-horizon & strict Top-1 curves regenerating **Figure 7** and **Table S16** |
| [`RARE_IST_R1_Replication_Package_20261204.zip`](replication_archives/RARE_IST_R1_Replication_Package_20261204.zip) | 1.05 MB | 65 | `e89a5d7c28f65229d063289d28017b674f13be70d74260c9d5ae956f909cea84` | Base R1 package (`scripts/run_all.py`, max dev. $9.44\times 10^{-16}$): 10-rule ablation (Table 6, S6), WADI 6-run audit, RE1-OB Panel A |
| [`RARE_IST_R1_Addendum_20261205.zip`](replication_archives/RARE_IST_R1_Addendum_20261205.zip) | 0.71 MB | 30 | `79ef028f11b187c3d2c444b4fc99b76996cb422f40766c84945e5610b9da9d6f` | Addendum (`scripts/verify_addendum.py`): RE1-OB $2\times 2\times 2$ factorial (Table S8 Panel B), 30-epoch ledger (Table S14), 5-min dedup (Table S15), power/MDE & 3-system check |

---

## Repository Structure

```text
.
├── README.md, QUICKSTART.md, REPRODUCIBILITY.md, EXPERIMENT_TO_CODE.md, DATA.md
├── FILE_INVENTORY.csv, SHA256SUMS.txt, LICENSE, NOTICE, CITATION.cff
├── configs/
│   ├── experiments.json          # Machine-readable registry (5 main + 6 supplement nodes)
│   ├── protocol_freeze.json      # Frozen 24-alpha grid, 16 cost pairs, 9 families, 3 seeds
│   └── joint_protocol.json       # Source-side joint rule & operating-level selector spec
├── experiments/
│   ├── main/                     # Main Manuscript experiments (exp01..exp05 -> Tables 1-6, Figs 1-9)
│   ├── supplement/               # Supplementary Material experiments (supp01..supp06 -> Tables S1-S16, Fig S1)
│   └── pipeline_30ep/            # Exact 30-epoch curve, figure, and LaTeX table build scripts
├── scripts/
│   ├── run_experiments.py        # Unified runner (--suite main|supplement|all, --only, --list, --dry-run, --json)
│   ├── reproduce_main.py         # Main Manuscript suite entrypoint
│   ├── reproduce_supplement.py   # Supplementary Material suite entrypoint
│   ├── reproduce_all.py          # Full suite + all 4 standalone clean-room archive verifiers
│   ├── verify_all_archives.py    # Unpacks & runs all 4 standalone ZIP verifiers in isolated temp dirs
│   ├── verify_repository.py      # Full checksum, inventory, registry, and compliance verifier
│   ├── generate_inventory.py     # Deterministic FILE_INVENTORY.csv & SHA256SUMS.txt generator
│   └── benchmark_runtime.py      # Single-threaded CPU latency/memory microbenchmark (C in {16, 64, 256})
├── src/
│   ├── rare/                     # First-party RARE core (memory, 102,342-param MQ encoder, gates, 2-of-3 & 10-rule agreement, Two-Cost NDU & exact Wilcoxon/Holm)
│   ├── rca/                      # Label-separated evidence schema & statistical ranker kernels (BARO, nSigma, CrGSTA)
│   └── baselines/                # External detector metadata & score-import contracts (no vendored code)
├── replication_archives/         # Exact untouched 4 standalone ZIPs + SHA256SUMS.txt
├── third_party/                  # Pinned commit lockfile, non-vendoring fetcher, and upstream license texts
├── tests/                        # Unit, integration, and release-hygiene tests
├── docs/                         # EXPERIMENT_MATRIX.md, REPRODUCTION.md, DATA_AND_THIRD_PARTY_SCOPE.md, TABLE_AND_FIGURE_REPRODUCIBILITY_INDEX.md, COLUMN_DICTIONARY.md
└── paper/                        # Clean self-contained LaTeX sources + compiled R1 manuscript (17 pp.) & supplement (11 pp.) PDFs
```

---

## Data & Third-Party Scope

Raw benchmark telemetry (including access-restricted **iTrust SWaT** and **WADI** recordings), step-level derived trajectories, trained model checkpoints (`.pt`/`.npz`), and third-party detector implementations (notably unlicensed **D3R**) are **not** distributed in this repository. See [DATA.md](DATA.md), [docs/DATA_AND_THIRD_PARTY_SCOPE.md](docs/DATA_AND_THIRD_PARTY_SCOPE.md), and [third_party/README.md](third_party/README.md) for original provider links and local rebuild instructions.

## Citation & License

First-party code, verification scripts, and documentation are licensed under **Apache-2.0** ([LICENSE](LICENSE); see [NOTICE](NOTICE)). Machine-readable citation metadata is in [CITATION.cff](CITATION.cff).
