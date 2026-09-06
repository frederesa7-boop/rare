# Reproducibility contract

The manuscript-audited experimental snapshot remains
`19d43f0850b3e9b33a45216d2f9c7de98e7c6409`. Documentation changes do not
replace that snapshot or certify a new experimental run.

The public package supports inspection, verification and supported
re-aggregation of compact released results. It does not include all raw data,
intermediate contexts, frozen scores, timelines, labels/masks and checkpoints
needed for exact end-to-end replay.

## Capability boundary

1. **Published-result verification.** The default `auto` mode selects
   `verify`. It reads existing compact artifacts and checks the implemented
   hashes/invariants. Run the standalone full expected-result manifest verifier
   as well as the runner; per-node checks alone do not compare that full manifest.
2. **Frozen-cache reevaluation.** Some producers expose this interface, but
   original round-relative replay inputs are external. The code's presence
   does not mean those inputs are publicly supplied.
3. **Training from contexts.** The r52/r66/r80/r81 same-evidence wrapper exists,
   conditional on all required external inputs. This is not a complete public
   raw-benchmark-to-context-to-result workflow.

A successful verify status does not mean an experiment was rerun or that every
claim in a later manuscript revision has been verified. The included suite
registry and the current manuscript must be distinguished.

## Environment and determinism

The historical environment description records Python 3.11.15 and NumPy 2.4.4,
and a Torch import/package-metadata inconsistency. Existing dependency files
use ranges and are not a fully pinned training lock.

The r81 aggregator has a deterministic aggregation procedure, but output
line endings and run metadata can differ across platforms. r52 does not enable
deterministic Torch/CUDA/cuDNN algorithms. Protocol interfaces alone do not
guarantee exact numerical or byte-identical raw replay.

## Navigation

Use [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for tested verification
commands, source-inspected optional aggregation, expected outputs and
historical checksum scope.

Read [DATA.md](DATA.md), [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)
and the unchanged [docs/RESULT_PROVENANCE.md](docs/RESULT_PROVENANCE.md).
CPU/alignment/score-store provenance gaps remain; no documentation edit
resolves them by changing results or replacing hashes.
