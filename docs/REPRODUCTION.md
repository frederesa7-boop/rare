# RARE: inspection, verification and supported re-aggregation

## Scope and version

The manuscript-audited experimental snapshot is
`19d43f0850b3e9b33a45216d2f9c7de98e7c6409`. This guide accompanies a
documentation and availability-packaging update: all original code,
configurations, result files and provenance hashes remain unchanged. Existing
derived audit files are added separately under `analysis_package/`.
Read [DATA.md](../DATA.md) and
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) first.

The public package is not complete end-to-end reproduction from raw data.
Missing external contexts, timelines, labels/masks, score stores and checkpoints
are not supplied by installing Python dependencies.

## Environment setup

Run commands from the repository root. In the commands below, `python` means
the interpreter you selected. The declared analysis environment uses Python
3.11 (`pyproject.toml`: `>=3.11,<3.12`).

For the compact verification commands below, the scripts use the Python
standard library and need no raw datasets or training installation. For use
of the package modules and the optional existing r81 aggregation interface,
install the core analysis dependencies in an isolated Python 3.11 environment:

```bash
python --version
python -m pip install -e .
```

This installation command is grounded in the existing `pyproject.toml`;
installation was not repeated during the documentation audit. The alternative
`requirements.txt` and `environment.yml` files are dependency ranges, not a
fully pinned, byte-reproducible training lock. The conda environment file also
includes Torch for training, which is not needed for compact verification.
Do not infer clean training reproducibility from the historical environment
descriptions; the existing Torch metadata inconsistency remains documented.

## Verify released artifacts without re-running experiments

```bash
python -B scripts/verify_repository.py --json
python -B scripts/verify_triage_release.py --json
python -B scripts/verify_published_results.py --experiment panel_protocol --json
python -B scripts/run_experiments.py --suite all --mode verify --python current --json
```

Expected results and limits:

| Command | Expected output | What it does not establish |
|---|---|---|
| `verify_repository.py --json` | `status: pass`, empty `failures` | No raw-data replay or validation of every manuscript claim; no whole-repository SHA256SUMS check |
| `verify_triage_release.py --json` without `--experiment` | `status: pass`, empty `failures`; expected-artifact records | Compares existing files with the expected-result manifest, not raw telemetry or statistical correctness |
| `verify_published_results.py --experiment panel_protocol --json` | `experiment: panel_protocol`, `status: published-result-verification`; locked context-manifest scope | Only this named registry entry; a manifest is not the external context store |
| runner `--suite all --mode verify` | `executed: true`, 42 results in `verify` mode with command return codes 0 | Verification commands ran, not experiments or aggregation; suite membership is not full current-manuscript coverage |

The previously documented bare invocation of `verify_published_results.py`
was invalid: `--experiment` is required. `panel_protocol` is a real ID in
`configs/experiments.json`.

The runner invokes `verify_triage_release.py --experiment ID` for individual
registry nodes. In that mode the script reports a computed hash but skips its
full manifest-comparison loop. Therefore do not omit the standalone full
`verify_triage_release.py --json` check above.

For separate suites, the existing supported commands are:

```bash
python -B scripts/run_experiments.py --suite main --mode verify --python current --json
python -B scripts/run_experiments.py --suite supplement --mode verify --python current --json
```

These commands print JSON to standard output and do not generate result tables.
Do not save audit logs into the frozen `artifacts/` tree.

## Inspect available commands

```bash
python -B scripts/run_experiments.py --suite all --list
python -B scripts/run_experiments.py --suite all --dry-run --json
```

The dry run reports `executed: false` and a command/input/output plan.
The current wrapper scripts `reproduce_main.py`, `reproduce_supplement.py`
and `reproduce_all.py` forward to this runner; their names do not mean they
generate paper tables.

## Original checksum inventories

`SHA256SUMS.txt` and `FILE_INVENTORY.csv` are deliberately retained unchanged
from the audited snapshot. Changed documentation will not match those historical
entries, and new documentation/analysis-package files are not listed.
They are **not** presented as freshly generated whole-package inventories.

To check the original full snapshot with GNU sha256sum, use a separate checkout
at the audited commit; do not switch a working directory containing user work:

```bash
git clone https://github.com/frederesa7-boop/rare.git rare-audited
git -C rare-audited checkout --detach 19d43f0850b3e9b33a45216d2f9c7de98e7c6409
cd rare-audited
sha256sum --check SHA256SUMS.txt
```

This is a POSIX/GNU-tools example, not a native PowerShell command.
During the audit, the equivalent byte checks were performed using PowerShell
`Get-FileHash`. The new `analysis_package/SHA256SUMS.txt` covers only that
directory (excluding itself); see its [verification instructions](../analysis_package/README.md).
A future whole-repository archive still needs a clearly scoped current
inventory. Do not regenerate or overwrite experimental provenance manifests
to make an availability update appear experimentally re-audited.

## Existing, limited re-aggregation interface

The following is a **source-inspected example, not executed during this
documentation update**. Its argparse, input paths and output names were checked.
It uses released per-seed same-evidence summaries, not raw benchmark data:

```bash
python experiments/producers/claude_round26_dual_envelope/r81_same_evidence_three_seed.py --seed-dir 42=artifacts/published/same_evidence_three_seed/seed_42_reference --seed-dir 43=artifacts/published/same_evidence_three_seed/seed_43 --seed-dir 44=artifacts/published/same_evidence_three_seed/seed_44 --out ../rare-reaggregation-local
```

Only run it in a separate, explicitly authorized re-aggregation task. Ensure
`../rare-reaggregation-local` does not already contain work: the script writes
or overwrites fixed output names. Never point `--out` at released artifacts.

Expected output filenames, from the existing implementation:

- `family_values.csv`
- `macro_summary.csv`
- `three_seed_summary.csv`
- `RUN_MANIFEST.json`
- `AUDIT.md`

Scope: the historical PACE/GRU-64/Linear QR same-evidence comparison for seeds
42/43/44. This is not an all-method or all-table reproduction command. Keep
frozen method labels unchanged. The generated run manifest contains local
paths and interpreter/Git state and must not be published without review.
Different line endings and environment metadata preclude assuming byte identity.

## Tables and figures

Existing compact table evidence includes
`artifacts/expected_results/triage/table2_family_values.csv`,
`table_lambda1.csv`, `table_A_LOFO_fixed_alpha_NDU.csv`,
`secondary_outcomes_macro.csv`, `secondary_outcomes_full.csv` and
`paired_statistics.csv`. Filenames refer to the inherited package; use
[EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md) to inspect its registry.

The repository does not supply a complete verified generation chain for all
current RARE main-paper and supplementary LaTeX tables/figures. Plotting routines
inside r60/r74 depend on their evaluator inputs and are not established here as
standalone current-paper figure generators. No such command is invented.

The existing six-family software-service classification and Supplementary
Table S1 compact results are supplied in
[analysis_package/software_service_subset/](../analysis_package/software_service_subset/README.md).
The original manifests close over all five referenced files. The old registry
does not check this addition; use the package's separate checksum instructions.
No subset aggregation or S1 LaTeX-generation script is added or claimed here.

## External replay and full training

The runner exposes some replay/full interfaces, but they require separately
available, rights-cleared inputs described in [DATA.md](../DATA.md). The public
package alone does not complete that chain. No replay or training commands
were run, and no experiment/configuration/result was changed by this update.
