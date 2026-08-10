# PACE three-seed reproducibility package

This repository accompanies the anonymous review manuscript **When to Ask Why: Alarm-Price-Aware Normal-Reference Gating for Online Root-Cause Analysis**. Its experiment inventory is locked to the latest three-seed paper project: seeds 42/43/44, nine equal-weight families, 2,012 admitted replay units, 24 alarm levels, and 41 alarm prices.

The default command selects **main-paper experiments only** and performs compact published-result verification. It does not start training:

```bash
python scripts/run_experiments.py
python scripts/run_experiments.py --suite main
python scripts/run_experiments.py --suite supplement
python scripts/run_experiments.py --suite all
```

Inspect the exact DAG without computation:

```bash
python scripts/run_experiments.py --list
python scripts/run_experiments.py --suite main --dry-run
python scripts/run_experiments.py --suite supplement --dry-run --json
```

The runner distinguishes three capabilities:

- `verify`: hash and semantic checks over the compact published evidence in this repository.
- `replay`: reevaluation from frozen score/timeline stores that are intentionally external.
- `full`: raw-context training where the producer chain is actually known. This is currently exposed for the r52/r66/r80/r81 same-evidence chain only.

`auto` always chooses `verify`. Explicit `replay` or `full` requests fail before execution when an input or environment variable is absent; no experiment is silently skipped.

Start with [QUICKSTART.md](QUICKSTART.md). Data placement and rights are in [DATA.md](DATA.md); scientific limits are in [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md); every paper claim is traced in [EXPERIMENT_TO_CODE.md](EXPERIMENT_TO_CODE.md).

## What is included

- The byte-preserved LaTeX dependency closure from the latest paper ZIP, including `main.bbl` required by `supplement.tex` and every referenced PDF figure.
- Reusable PACE/RCA implementation modules and the actual r52/r60/r66/r70-r81 producer/evaluator scripts with their audited import closure.
- Compact frozen CSV/JSON evidence for primary NDU, Top-1 sensitivity, NDU+/EDU+, HEDU+, same-evidence controls, ablations, and CPU measurements.
- Public, repository-relative provenance, SHA-256 inventories, tests, and release-hygiene checks.

## What is not included

Raw datasets, 2,012-context stores, timelines, NPZ score exports, model checkpoints, restricted release archives, third-party repository histories, and large result trees are not Git content. The prior restricted archives are not redistributed because their manifests require rights review.

## Important interpretation boundary

The same-evidence rows labelled `PACE` use score stores inferred from `r66_train_2branch.py --mode dual2 --drop local`. This is the memory-expert variant; its NPZ metadata does not record the drop flag. The mapping is supported by directory names and producer code, but is not self-proving inside each score file. This package preserves that fact rather than relabelling the published values.

The workspace used to assemble this package was not a Git repository. No commit or repository URL is claimed here.
