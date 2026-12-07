# Benchmark Data & External Dependency Acquisition Guide

Raw benchmark telemetry, ground-truth fault/root labels, step-level derived trajectories, and trained model checkpoints are **not redistributed** in this repository. All offline verification scripts operate strictly on the aggregate operating curves and compact summaries bundled in [`replication_archives/`](replication_archives/).

## Official Benchmark Dataset Providers

| Family | Domain | Official Source | Redistribution Note |
| --- | --- | --- | --- |
| **SWaT** | Industrial control (ICS) | https://www.sutd.edu.sg/itrust/itrust-labs/datasets/ | **Access restricted:** request from iTrust (SUTD); redistribution prohibited |
| **WADI** | Industrial control (ICS) | https://www.sutd.edu.sg/itrust/itrust-labs/datasets/ | **Access restricted:** request from iTrust (SUTD); redistribution prohibited |
| **RCAEval** | Microservices (7 subsets incl. RE1-OB) | https://doi.org/10.5281/zenodo.14590730 | Public Zenodo archive |
| **Eadro** | Microservices (SN) | https://doi.org/10.5281/zenodo.7615394 | Public Zenodo archive |
| **GAIA** | Online services | https://github.com/CloudWise-OpenSource/GAIA-DataSet | Public GitHub repository |
| **DejaVu** | Online services (A1/A2/C) | https://doi.org/10.5281/zenodo.6955909 | Public Zenodo archive |
| **PetShop** | Online services | https://github.com/amazon-science/petshop-root-cause-analysis | Apache-2.0 code / CC-BY-4.0 data |
| **Nezha** | Microservices (OB/TT) | https://github.com/IntelligentDDS/Nezha | Public GitHub repository |
| **LEMMA-RCA** | Hybrid IT/OT | https://lemma-rca.github.io/ | Official project links |

## Third-Party Baselines (Not Vendored)

Exact upstream commit hashes and license notes are pinned in [`third_party/versions.lock.json`](third_party/versions.lock.json) and [`third_party/README.md`](third_party/README.md). Use `third_party/fetch.py` to create detached local checkouts outside version control. **D3R** has no declared license in its pinned snapshot and is strictly external-only.

For complete audit details, see [`docs/DATA_AND_THIRD_PARTY_SCOPE.md`](docs/DATA_AND_THIRD_PARTY_SCOPE.md).
