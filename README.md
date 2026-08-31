# TRIAGE

**Temporal Reference Integration for Agreement-Gated Exposure**

Reproducibility package for:

**“TRIAGE: Temporal Reference Integration for Agreement-Gated
Non-Anticipating RCA Exposure”**

Authors: Mingyu Yuan, Ji Li, Lan Jin, and Chuanwen Li

Repository: https://github.com/frederesa7-boop/triage

```bash
git clone https://github.com/frederesa7-boop/triage.git
```

TRIAGE keeps the upstream RCA ranking fixed and exposes it only when
Historical, Global, and Local references reach fixed 2-of-3 agreement. The
locked panel uses seeds 42/43/44, nine equal-weight families, 2,012 admitted
replay units, and 24 alpha levels. The paper's LaTeX/PDF files are intentionally
not part of this code-only repository.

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

`auto` always chooses `verify`. Explicit `replay` or `full` requests fail before
execution when an input or environment variable is absent; no experiment is
silently skipped. The complete TRIAGE main/supplement mapping is in
[`docs/EXPERIMENT_MATRIX.md`](docs/EXPERIMENT_MATRIX.md).

Start with [QUICKSTART.md](QUICKSTART.md). Data placement and rights are in [DATA.md](DATA.md); scientific limits are in [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md); every paper claim is traced in [EXPERIMENT_TO_CODE.md](EXPERIMENT_TO_CODE.md).

## What is included

- Reusable TRIAGE/RCA implementation modules, including the legacy-compatible
  `src/pace/` package path, and the r52/r60/r66/r70-r81 producer/evaluator
  scripts with their audited import closure.
- Compact frozen CSV/JSON evidence for the full main-paper and supplement inventory: lambda matrices, exact-root NDU, NDU+/EDU+, HEDU+, LOFO fixed points, reference controls, aggregation/window sensitivity, paired inference, ablations, and CPU measurements.
- Public, repository-relative provenance, SHA-256 inventories, tests, and release-hygiene checks.

## What is not included

Manuscript source files, raw datasets, 2,012-context stores, timelines, NPZ score exports, model checkpoints, restricted release archives, third-party repository histories, and large result trees are not Git content. The prior restricted archives are not redistributed because their manifests require rights review.

## Important interpretation boundary

The same-evidence rows labelled `TRIAGE` use the frozen reference-agreement
action interface and the score stores declared by the producer manifests. Any
mapping that is provenance-inferred rather than self-recorded remains stated in
`docs/KNOWN_LIMITATIONS.md` rather than silently relabelled.

The initial assembly workspace was not a Git repository. This public repository maintains the subsequent version history of the code-only reproducibility package.

## Citation

Mingyu Yuan, Ji Li, Lan Jin, and Chuanwen Li, “TRIAGE: Temporal Reference
Integration for Agreement-Gated Non-Anticipating RCA Exposure,” manuscript
submitted to *IEEE Transactions on Network and Service Management*, 2026.

```bibtex
@misc{yuan2026triage,
  title  = {TRIAGE: Temporal Reference Integration for Agreement-Gated Non-Anticipating RCA Exposure},
  author = {Yuan, Mingyu and Li, Ji and Jin, Lan and Li, Chuanwen},
  note   = {Manuscript submitted to IEEE Transactions on Network and Service Management},
  year   = {2026}
}
```
